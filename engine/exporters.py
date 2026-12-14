r"""
engine/exporters.py - Multi-Model Academic Exporter (esttab)
Supports:
1. Side-by-side multi-model regression tables with significance stars.
2. Formats standard errors in parentheses when inference is valid.
3. Summary rows: Observations, R-squared, Adjusted R-squared, F-statistic, etc.
4. Native LaTeX booktabs export (\toprule, \midrule, \bottomrule).
5. Native Word (.docx) table export via python-docx.
6. HTML table export with modern responsive styling.
7. CSV export.
"""

import csv
import math
import os
from numbers import Real

from engine.formatter import display_number
import numpy as np
import pandas as pd



def excel_result_format(value):
    """Excel display mask for a numeric result. The cell retains its numeric value."""
    magnitude = abs(value)
    if magnitude >= 1_000_000 or isinstance(value, (int, np.integer)):
        return "#,##0"
    if 0 < magnitude < 0.0001:
        return "0.0000E+00"
    return "#,##0.0000"


def _write_table_rows(filepath, rows):
    if os.path.splitext(filepath)[1].lower() == ".xlsx":
        from openpyxl import Workbook
        from openpyxl.utils import get_column_letter

        book = Workbook()
        sheet = book.active
        for row_index, row in enumerate(rows, 1):
            for col_index, value in enumerate(row, 1):
                if pd.isna(value) or (isinstance(value, Real) and not math.isfinite(value)):
                    value = None
                cell = sheet.cell(row=row_index, column=col_index, value=value)
                if isinstance(value, str):
                    cell.data_type = "s"
                elif isinstance(value, Real):
                    cell.number_format = excel_result_format(value)
                column = sheet.column_dimensions[get_column_letter(col_index)]
                width = len(value) if isinstance(value, str) else len(display_number(value)) if isinstance(value, Real) else 0
                column.width = max(column.width, width + 2)
        book.save(filepath)
        book.close()
    else:
        with open(filepath, "w", encoding="utf-8", newline="") as output:
            csv.writer(output).writerows([None if pd.isna(value) else value for value in row] for row in rows)


class ModelTableExporter:
    """Exports stored estimation models to LaTeX booktabs, Word, HTML, or CSV."""

    def __init__(self, models_dict, options=None):
        self.models = models_dict
        self.options = options or {}

    def _get_unique_vars(self):
        all_vars = []
        for m in self.models.values():
            for row in m.get('coefs', []):
                name = row['name']
                if name not in all_vars and name not in ('_cons', 'Intercept'):
                    all_vars.append(name)
        if any(any(r['name'] in ('_cons', 'Intercept') for r in m.get('coefs', [])) for m in self.models.values()):
            all_vars.append('_cons')
        return all_vars

    def _coefficient_rows(self):
        """Expose only usable inference, leaving the stored fits untouched."""
        columns = [{r["name"]: r for r in m.get("coefs", [])} for m in self.models.values()]
        for name in self._get_unique_vars():
            cells = []
            for model, column in zip(self.models.values(), columns):
                row = column.get(name, column.get("Intercept") if name == "_cons" else None)
                if row is None:
                    cells.append((None, None, None))
                elif not model.get("converged", True):
                    cells.append((row["coef"], None, None))
                else:
                    cells.append((row["coef"], row.get("se"), row.get("p")))
            yield name, cells

    def _display_rows(self, *, latex=False):
        for name, cells in self._coefficient_rows():
            coefficients, errors = [], []
            for b, se, p in cells:
                stars = ""
                if p is not None and 0 <= p < 0.1:
                    stars = "***" if p < 0.01 else "**" if p < 0.05 else "*"
                    if latex:
                        stars = r"\textsuperscript{" + stars + "}"
                coefficients.append("" if b is None else display_number(b) + stars)
                errors.append("" if se is None else f"({display_number(se)})")
            yield name, coefficients, errors

    def _fit_rows(self):
        models = self.models.values()
        for key, label in (("r2", "R-squared"), ("pseudo_r2", "Pseudo R-squared"),
                           ("r2_within", "Within R-squared")):
            # reghdfe also exposes its within fit under the generic r2 alias.
            values = [None if key == "r2" and "r2_within" in m else m.get(key) for m in models]
            if any(value is not None for value in values):
                yield [label, *values]
        if any(not m.get("converged", True) for m in models):
            warning = "Did not converge (invalid inference)"
            yield ["Inference", *(None if m.get("converged", True) else warning for m in models)]

    def _display_fit_rows(self):
        for label, *values in self._fit_rows():
            yield label, ["" if v is None else v if isinstance(v, str) else display_number(v)
                          for v in values]

    def _show_legend(self):
        return any(m.get("converged", True) for m in self.models.values())

    def to_ascii_text(self):
        """Generates monospace text comparison table."""
        if not self.models:
            return "no estimation models available to compare"

        body = list(self._display_rows())
        summary = list(self._display_fit_rows())
        label_w = max([14] + [len(row[0]) for row in body + summary])
        col_w = max(16, *(len(name) for name in self.models),
                    *(len(v) for _, values in summary for v in values),
                    *(len(v) for _, coefs, errors in body for v in coefs + errors))
        divider = "-" * (label_w + 1) + "+" + "-" * ((col_w + 1) * len(self.models))

        def line(label, values):
            return f"{label:<{label_w}} | " + " ".join(f"{v:^{col_w}}" for v in values)

        lines = [line("Variable", self.models), divider]
        for name, coefficients, errors in body:
            lines.append(line(name, coefficients))
            lines.append(line("", errors))
        lines.append(divider)
        lines.append(line("Observations", (f"{m.get('n', 0):,}" for m in self.models.values())))
        lines.extend(line(label, values) for label, values in summary)
        lines.append(divider)
        if self._show_legend():
            lines.append("* p<0.10, ** p<0.05, *** p<0.01; standard errors in parentheses")
        return "\n".join(lines)

    def to_latex_booktabs(self, title="Regression Results", label="tab:regression"):
        """Generates production-grade LaTeX table with booktabs formatting."""
        n_models = len(self.models)
        align = "l" + "c" * n_models

        lines = [
            "% Requires \\usepackage{booktabs} in document preamble",
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{{title}}}",
            f"\\label{{{label}}}",
            f"\\begin{{tabular}}{{{align}}}",
            "\\toprule"
        ]

        # Model headers
        headers = [" "] + [m_name.replace("_", "\\_") for m_name in self.models.keys()]
        lines.append(" & ".join(headers) + " \\\\")
        lines.append("\\midrule")

        # Coefficients and standard errors
        for v, coefficients, errors in self._display_rows(latex=True):
            c_line = [v.replace("_", "\\_"), *coefficients]
            s_line = [" ", *errors]
            lines.append(" & ".join(c_line) + " \\\\")
            lines.append(" & ".join(s_line) + " \\\\[0.4ex]")

        lines.append("\\midrule")
        lines.append("Observations & " + " & ".join(f"{m.get('n', 0):,}" for m in self.models.values()) + " \\\\")

        for stat, values in self._display_fit_rows():
            lines.append(" & ".join([stat, *values]) + " \\\\")

        lines.append("\\bottomrule")
        if self._show_legend():
            lines.append(f"\\multicolumn{{{n_models + 1}}}{{l}}{{\\footnotesize * p$<$0.10, ** p$<$0.05, *** p$<$0.01. Standard errors in parentheses.}}")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        return "\n".join(lines)

    def to_html(self, title="Regression Results"):
        """Generates clean HTML table with modern CSS styling."""
        lines = [
            "<style>",
            "table.potatostics-table { border-collapse: collapse; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; font-size: 14px; margin: 16px 0; width: 100%; }",
            "table.potatostics-table th, table.potatostics-table td { padding: 8px 14px; text-align: center; }",
            "table.potatostics-table th:first-child, table.potatostics-table td:first-child { text-align: left; }",
            "table.potatostics-table thead tr { border-top: 2px solid #222; border-bottom: 1px solid #222; }",
            "table.potatostics-table tbody tr.se-row { color: #555; }",
            "table.potatostics-table tbody tr.mid-sep { border-top: 1px solid #ddd; }",
            "table.potatostics-table tfoot tr { border-top: 1px solid #222; border-bottom: 2px solid #222; }",
            "table.potatostics-table caption { font-weight: bold; font-size: 16px; margin-bottom: 8px; text-align: left; }",
            "</style>",
            "<table class='potatostics-table'>",
            f"<caption>{title}</caption>",
            "<thead><tr><th>Variable</th>" + "".join(f"<th>{name}</th>" for name in self.models.keys()) + "</tr></thead>",
            "<tbody>"
        ]

        for v, coefficients, errors in self._display_rows():
            c_row = [f"<td><strong>{v}</strong></td>", *(f"<td>{x}</td>" for x in coefficients)]
            s_row = ["<td></td>", *(f"<td>{x}</td>" for x in errors)]
            lines.append("<tr>" + "".join(c_row) + "</tr>")
            lines.append("<tr class='se-row'>" + "".join(s_row) + "</tr>")

        lines.append("<tr class='mid-sep'><td>Observations</td>" + "".join(f"<td>{m.get('n', 0):,}</td>" for m in self.models.values()) + "</tr>")
        for stat, values in self._display_fit_rows():
            lines.append(f"<tr><td>{stat}</td>" + "".join(f"<td>{x}</td>" for x in values) + "</tr>")
        lines.append("</tbody>")
        if self._show_legend():
            lines.append(f"<tfoot><tr><td colspan='{len(self.models)+1}' style='text-align:left; font-size:12px; color:#666;'>* p&lt;0.10, ** p&lt;0.05, *** p&lt;0.01; standard errors in parentheses</td></tr></tfoot>")
        lines.append("</table>")
        return "\n".join(lines)

    def to_docx(self, filepath, title="Regression Results"):
        """Exports professional Word (.docx) table using python-docx."""
        try:
            import docx
            from docx.shared import Pt
            from docx.enum.table import WD_TABLE_ALIGNMENT
        except ImportError:
            raise ImportError("python-docx is required for docx export")

        doc = docx.Document()
        doc.add_heading(title, level=2)

        n_cols = len(self.models) + 1
        table = doc.add_table(rows=1, cols=n_cols)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style = 'Light Shading Accent 1' if 'Light Shading Accent 1' in doc.styles else 'Table Grid'

        # Header row
        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = "Variable"
        for i, m_name in enumerate(self.models.keys(), 1):
            hdr_cells[i].text = str(m_name)

        # Coefficient rows
        for v, coefficients, errors in self._display_rows():
            row_c = table.add_row().cells
            row_s = table.add_row().cells
            row_c[0].text = v
            for i, (b, se) in enumerate(zip(coefficients, errors), 1):
                row_c[i].text = b
                row_s[i].text = se

        # Summary rows
        row_n = table.add_row().cells
        row_n[0].text = "Observations"
        for i, m in enumerate(self.models.values(), 1):
            row_n[i].text = f"{m.get('n', 0):,}"

        for stat, values in self._display_fit_rows():
            row = table.add_row().cells
            row[0].text = stat
            for i, value in enumerate(values, 1):
                row[i].text = value

        if self._show_legend():
            p_note = doc.add_paragraph("* p<0.10, ** p<0.05, *** p<0.01. Standard errors in parentheses.")
            p_note.runs[0].font.size = Pt(9)
            p_note.runs[0].font.italic = True

        doc.save(filepath)
        return f"(Word table exported to {filepath})"

    def _numeric_rows(self):
        yield ["Variable", *self.models]
        for name, cells in self._coefficient_rows():
            coefficients, errors, p_values = zip(*cells)
            yield [name, *coefficients]
            yield ["Std. err.", *errors]
            yield ["p-value", *p_values]
        yield ["Observations", *(m.get("n") for m in self.models.values())]
        yield from self._fit_rows()

    def to_csv(self, filepath):
        _write_table_rows(filepath, self._numeric_rows())
        return f"(CSV table exported to {filepath})"

    def to_xlsx(self, filepath):
        _write_table_rows(filepath, self._numeric_rows())
        return f"(Excel table exported to {filepath})"

    def export(self, filepath):
        """Exports the table to a file based on file extension (.tex, .docx, .html, .csv)."""
        ext = os.path.splitext(filepath)[1].lower()
        dir_name = os.path.dirname(os.path.abspath(filepath))
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        if ext in (".tex", ".latex"):
            content = self.to_latex_booktabs()
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            return f"(LaTeX table exported to {filepath})"
        elif ext == ".docx":
            return self.to_docx(filepath)
        elif ext in (".html", ".htm"):
            content = self.to_html()
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            return f"(HTML table exported to {filepath})"
        elif ext == ".xlsx":
            return self.to_xlsx(filepath)
        elif ext == ".csv":
            return self.to_csv(filepath)
        else:
            content = self.to_latex_booktabs()
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            return f"(LaTeX table exported to {filepath})"


class DemographicTableExporter:
    """Table 1 / Demographic and Balance Table Exporter (Demographic summary table)."""

    def __init__(self, df, varlist=None, by_var=None, val_labels=None, val_label_names=None):
        import scipy.stats as stats
        self.stats = stats
        self.df = df.copy()
        self.by_var = by_var
        self.val_labels = val_labels or {}
        self.val_label_names = val_label_names or {}

        if by_var and by_var in self.df.columns:
            self.df = self.df.dropna(subset=[by_var])

        if not varlist:
            self.raw_varlist = [c for c in self.df.columns if c != by_var]
        else:
            self.raw_varlist = varlist

        self.parsed_vars = []
        for v in self.raw_varlist:
            if v.startswith("i."):
                col = v[2:]
                if col in self.df.columns:
                    self.parsed_vars.append({'name': col, 'categorical': True})
            else:
                col = v
                if col in self.df.columns:
                    is_cat = (
                        pd.api.types.is_object_dtype(self.df[col]) or
                        str(self.df[col].dtype) == 'category' or
                        (pd.api.types.is_numeric_dtype(self.df[col]) and self.df[col].nunique() <= 5)
                    )
                    self.parsed_vars.append({'name': col, 'categorical': is_cat})

        self.groups = []
        self.group_labels = {}
        if self.by_var and self.by_var in self.df.columns:
            self.groups = sorted(self.df[self.by_var].dropna().unique())
            lbl_map = self.val_labels.get(self.val_label_names.get(self.by_var, "")) or self.val_labels.get(self.by_var, {})
            for g in self.groups:
                g_key = int(g) if isinstance(g, (int, float, np.integer, np.floating)) and float(g).is_integer() else g
                self.group_labels[g] = str(lbl_map.get(g, lbl_map.get(g_key, g)))

        self.numeric_rows = []
        self.rows = self._build_rows()

    def _get_val_label(self, var, val):
        lbl_map = self.val_labels.get(self.val_label_names.get(var, "")) or self.val_labels.get(var, {})
        v_key = int(val) if isinstance(val, (int, float, np.integer, np.floating)) and float(val).is_integer() else val
        return str(lbl_map.get(val, lbl_map.get(v_key, val)))

    def _format_p(self, p):
        if pd.isna(p):
            return ""
        if p < 0.001:
            return "<0.001"
        return f"{p:.3f}"

    def _build_rows(self):
        rows = []
        n_total = len(self.df)

        for item in self.parsed_vars:
            var = item['name']
            is_cat = item['categorical']

            if not is_cat:
                # Continuous variable
                # Total
                s_tot = self.df[var].dropna()
                mean_tot, sd_tot = s_tot.mean(), s_tot.std()
                tot_str = f"{display_number(mean_tot, '.2f')} ({display_number(sd_tot, '.2f')})"
                means, deviations = [], []

                group_vals = {}
                p_val = None
                if self.groups:
                    group_series = []
                    for g in self.groups:
                        s_g = self.df[self.df[self.by_var] == g][var].dropna()
                        group_mean, group_sd = s_g.mean(), s_g.std()
                        means.append(group_mean)
                        deviations.append(group_sd)
                        group_vals[g] = f"{display_number(group_mean, '.2f')} ({display_number(group_sd, '.2f')})"
                        group_series.append(s_g)
                    try:
                        if len(self.groups) == 2 and all(len(group) >= 2 for group in group_series):
                            _, p_val = self.stats.ttest_ind(group_series[0], group_series[1], equal_var=False)
                        elif len(self.groups) > 2 and all(len(group) for group in group_series):
                            _, p_val = self.stats.f_oneway(*group_series)
                    except Exception:
                        p_val = None

                self.numeric_rows.append([var, 'Mean', *means, mean_tot, p_val])
                self.numeric_rows.append([var, 'Std. dev.', *deviations, sd_tot, None])
                rows.append({
                    'type': 'continuous',
                    'label': var,
                    'group_vals': group_vals,
                    'total': tot_str,
                    'p': self._format_p(p_val)
                })

            else:
                # Categorical variable
                # Calculate p-value across groups
                p_val = None
                if self.groups:
                    try:
                        ct = pd.crosstab(self.df[var], self.df[self.by_var])
                        _, p_val, _, _ = self.stats.chi2_contingency(ct)
                    except Exception:
                        p_val = None

                self.numeric_rows.append([var, '', *([None] * len(self.groups)), None, p_val])
                rows.append({
                    'type': 'cat_header',
                    'label': var,
                    'group_vals': {g: "" for g in self.groups},
                    'total': "",
                    'p': self._format_p(p_val)
                })

                levels = sorted(self.df[var].dropna().unique())
                for lvl in levels:
                    lvl_lbl = self._get_val_label(var, lvl)
                    n_tot_lvl = (self.df[var] == lvl).sum()
                    pct_tot = (n_tot_lvl / n_total * 100) if n_total > 0 else 0
                    lvl_tot_str = f"{n_tot_lvl:,} ({pct_tot:.1f}%)"

                    group_vals = {}
                    counts, percentages = [], []
                    for g in self.groups:
                        df_g = self.df[self.df[self.by_var] == g]
                        n_g = len(df_g)
                        n_g_lvl = (df_g[var] == lvl).sum()
                        pct_g = (n_g_lvl / n_g * 100) if n_g > 0 else 0
                        counts.append(n_g_lvl)
                        percentages.append(pct_g)
                        group_vals[g] = f"{n_g_lvl:,} ({pct_g:.1f}%)"

                    self.numeric_rows.append([lvl_lbl, 'Count', *counts, n_tot_lvl, None])
                    self.numeric_rows.append([lvl_lbl, 'Percent', *percentages, pct_tot, None])
                    rows.append({
                        'type': 'cat_level',
                        'label': f"  {lvl_lbl}",
                        'group_vals': group_vals,
                        'total': lvl_tot_str,
                        'p': ""
                    })

        return rows

    def to_ascii_text(self):
        col_w = 22
        lines = []
        n_total = len(self.df)

        # Header
        hdr = f"{'Variable':<26}"
        if self.groups:
            for g in self.groups:
                g_lbl = self.group_labels[g]
                n_g = (self.df[self.by_var] == g).sum()
                col_txt = f"{g_lbl} (N={n_g:,})"
                hdr += f" {col_txt:^{col_w}}"
        hdr += f" {'Total (N=' + f'{n_total:,}' + ')':^{col_w}}"
        if self.groups:
            hdr += f" {'p-value':^10}"

        sep = "-" * len(hdr)
        lines.append(sep)
        lines.append(hdr)
        lines.append(sep)

        for r in self.rows:
            line = f"{r['label']:<26}"
            if self.groups:
                for g in self.groups:
                    val_str = r['group_vals'].get(g, "")
                    line += f" {val_str:^{col_w}}"
            line += f" {r['total']:^{col_w}}"
            if self.groups:
                p_str = r['p']
                line += f" {p_str:^10}"
            lines.append(line)

        lines.append(sep)
        return "\n".join(lines)

    def to_dataframe(self):
        cols = ["Variable"]
        if self.groups:
            for g in self.groups:
                g_lbl = self.group_labels[g]
                n_g = (self.df[self.by_var] == g).sum()
                cols.append(f"{g_lbl} (N={n_g})")
        cols.append(f"Total (N={len(self.df)})")
        if self.groups:
            cols.append("p-value")

        data_rows = []
        for r in self.rows:
            row = [r['label']]
            if self.groups:
                for g in self.groups:
                    row.append(r['group_vals'].get(g, ""))
            row.append(r['total'])
            if self.groups:
                row.append(r['p'])
            data_rows.append(row)

        return pd.DataFrame(data_rows, columns=cols)

    def to_csv(self, filepath):
        header = ["Variable", "Statistic", *[f"{self.group_labels[g]} (N={(self.df[self.by_var] == g).sum()})" for g in self.groups],
                  f"Total (N={len(self.df)})", "p-value"]
        rows = [header, *self.numeric_rows]
        if not self.groups:
            rows = [row[:-1] for row in rows]
        _write_table_rows(filepath, rows)
        return f"(Demographic table exported to {filepath})"

    def to_latex_booktabs(self, title="Demographic and Summary Statistics", label="tab:demographics"):
        df_out = self.to_dataframe()
        cols = df_out.columns.tolist()
        align = "l" + "c" * (len(cols) - 1)
        lines = [
            "% Requires \\usepackage{booktabs} in document preamble",
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{{title}}}",
            f"\\label{{{label}}}",
            f"\\begin{{tabular}}{{{align}}}",
            "\\toprule",
            " & ".join(cols) + " \\\\",
            "\\midrule"
        ]
        for _, row in df_out.iterrows():
            escaped = [str(x).replace("%", "\\%").replace("&", "\\&").replace("_", "\\_") for x in row]
            lines.append(" & ".join(escaped) + " \\\\")
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}"
        ])
        return "\n".join(lines)

    def to_docx(self, filepath):
        try:
            import docx
        except ImportError:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(self.to_ascii_text())
            return f"(Word export fell back to text file: {filepath})"

        df_out = self.to_dataframe()
        doc = docx.Document()
        table = doc.add_table(rows=len(df_out) + 1, cols=len(df_out.columns))
        table.style = 'Table Grid'

        # Header
        for c_idx, col in enumerate(df_out.columns):
            cell = table.cell(0, c_idx)
            cell.text = str(col)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.bold = True

        # Data
        for r_idx, row in df_out.iterrows():
            for c_idx, val in enumerate(row):
                table.cell(r_idx + 1, c_idx).text = str(val)

        doc.save(filepath)
        return f"(Word table exported to {filepath})"

    def export(self, filepath):
        ext = os.path.splitext(filepath)[1].lower()
        dir_name = os.path.dirname(os.path.abspath(filepath))
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        if ext in (".csv", ".xlsx"):
            return self.to_csv(filepath)
        elif ext in (".tex", ".latex"):
            content = self.to_latex_booktabs()
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            return f"(LaTeX table exported to {filepath})"
        elif ext in (".docx",):
            return self.to_docx(filepath)
        elif ext in (".html", ".htm"):
            df_out = self.to_dataframe()
            html = df_out.to_html(index=False, classes="table table-striped")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(html)
            return f"(HTML table exported to {filepath})"
        else:
            return self.to_csv(filepath)


