"""Comprehensive Report Generation Engine producing professional HTML and PDF reports."""
import io
import datetime
from typing import Dict, Any, List, Optional
import jinja2
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.pdfgen import canvas

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>Rapport d'Ingénierie & Nettoyage des Données — {{ dataset_name }}</title>
    <style>
        :root {
            --primary: #2563eb;
            --primary-dark: #1d4ed8;
            --success: #16a34a;
            --warning: #f59e0b;
            --danger: #dc2626;
            --bg-light: #f8fafc;
            --card-bg: #ffffff;
            --text-main: #0f172a;
            --text-muted: #64748b;
            --border: #e2e8f0;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-light);
            color: var(--text-main);
            margin: 0;
            padding: 40px 20px;
            line-height: 1.5;
        }
        .container {
            max-width: 1000px;
            margin: 0 auto;
        }
        .header {
            background: linear-gradient(135deg, #1e293b, #0f172a);
            color: #ffffff;
            padding: 32px;
            border-radius: 12px;
            margin-bottom: 24px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }
        .header h1 {
            margin: 0 0 8px 0;
            font-size: 28px;
            font-weight: 700;
        }
        .header p {
            margin: 0;
            color: #94a3b8;
            font-size: 14px;
        }
        .card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }
        .card h2 {
            margin-top: 0;
            font-size: 20px;
            border-bottom: 2px solid #f1f5f9;
            padding-bottom: 12px;
            color: #1e293b;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 16px;
        }
        .metric-box {
            background: #f8fafc;
            border: 1px solid var(--border);
            padding: 16px;
            border-radius: 8px;
            text-align: center;
        }
        .metric-value {
            font-size: 24px;
            font-weight: 700;
            color: var(--primary);
        }
        .metric-label {
            font-size: 13px;
            color: var(--text-muted);
            margin-top: 4px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
            margin-top: 12px;
        }
        th, td {
            text-align: left;
            padding: 12px;
            border-bottom: 1px solid var(--border);
        }
        th {
            background-color: #f8fafc;
            color: var(--text-muted);
            font-weight: 600;
        }
        .badge {
            display: inline-block;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 12px;
            font-weight: 600;
        }
        .badge-pass { background-color: #dcfce7; color: #166534; }
        .badge-warn { background-color: #fef3c7; color: #92400e; }
        .badge-fail { background-color: #fee2e2; color: #991b1b; }
        .badge-blue { background-color: #dbeafe; color: #1e40af; }
        .score-circle {
            display: inline-block;
            background: #2563eb;
            color: white;
            font-size: 20px;
            font-weight: bold;
            padding: 6px 14px;
            border-radius: 20px;
        }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>DataPrep Studio — Rapport d'Exécution & Préparation ML</h1>
        <p>Dataset : <strong>{{ dataset_name }}</strong> | Date d'analyse : {{ report_date }}</p>
    </div>

    <!-- Synthèse & Santé -->
    <div class="card">
        <h2>
            <span>1. Résumé Exécutif & Santé des Données</span>
            <span class="score-circle">Santé : {{ health.score }}/100 (Grade {{ health.grade }})</span>
        </h2>
        <div class="metrics-grid">
            <div class="metric-box">
                <div class="metric-value">{{ raw_shape[0] }} &rarr; {{ current_shape[0] }}</div>
                <div class="metric-label">Évolution Lignes</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{{ raw_shape[1] }} &rarr; {{ current_shape[1] }}</div>
                <div class="metric-label">Évolution Colonnes</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{{ total_transformations }}</div>
                <div class="metric-label">Opérations Appliquées</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{{ validation.overall_status }}</div>
                <div class="metric-label">Statut ML-Ready</div>
            </div>
        </div>
    </div>

    <!-- Journal d'Audit Complet -->
    <div class="card">
        <h2>2. Journal Chronologique des Transformations Appliquées</h2>
        {% if audit_log %}
        <table>
            <thead>
                <tr>
                    <th>#</th>
                    <th>Horodatage</th>
                    <th>Opération</th>
                    <th>Colonne(s)</th>
                    <th>Description & Justification</th>
                    <th>Impact Dimensions</th>
                </tr>
            </thead>
            <tbody>
                {% for entry in audit_log %}
                <tr>
                    <td>{{ loop.index }}</td>
                    <td>{{ entry.timestamp }}</td>
                    <td><span class="badge badge-blue">{{ entry.operation }}</span></td>
                    <td>{{ entry.columns | join(', ') if entry.columns else 'Dataset entier' }}</td>
                    <td>{{ entry.description }}</td>
                    <td>{{ entry.rows_before }} &times; {{ entry.cols_before }} &rarr; {{ entry.rows_after }} &times; {{ entry.cols_after }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% else %}
        <p>Aucune transformation n'a été appliquée au dataset original.</p>
        {% endif %}
    </div>

    <!-- Préparation ML & Validation Finale -->
    <div class="card">
        <h2>3. Validation de Préparation au Machine Learning</h2>
        <table>
            <thead>
                <tr>
                    <th>Contrôle de Conformité</th>
                    <th>Statut</th>
                    <th>Diagnostic Détaillé</th>
                </tr>
            </thead>
            <tbody>
                {% for check in validation.checks %}
                <tr>
                    <td><strong>{{ check.name }}</strong></td>
                    <td>
                        {% if check.status == 'PASS' %}
                        <span class="badge badge-pass">VALIDÉ</span>
                        {% elif check.status == 'WARNING' %}
                        <span class="badge badge-warn">ATTENTION</span>
                        {% else %}
                        <span class="badge badge-fail">ÉCHEC</span>
                        {% endif %}
                    </td>
                    <td>{{ check.message }} <em>({{ check.details }})</em></td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
</div>
</body>
</html>
"""

class NumberedCanvas(canvas.Canvas):
    """Adds page numbers to PDF canvas."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            super().showPage()
        super().save()

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 9)
        self.setFillColor(colors.HexColor("#64748b"))
        page_str = f"Page {self._pageNumber} sur {page_count}"
        self.drawRightString(A4[0] - 40, 30, page_str)
        self.drawString(40, 30, "DataPrep Studio — Rapport d'Exécution & Préparation ML")
        self.restoreState()

class ReportEngine:
    """Generates professional HTML and PDF reports."""

    @classmethod
    def generate_html_report(
        cls,
        dataset_name: str,
        raw_shape: List[int],
        current_shape: List[int],
        health: Dict[str, Any],
        audit_log: List[Dict[str, Any]],
        validation: Dict[str, Any],
    ) -> str:
        """Renders comprehensive HTML report."""
        template = jinja2.Template(HTML_TEMPLATE)
        return template.render(
            dataset_name=dataset_name,
            report_date=datetime.datetime.now().strftime("%d/%m/%Y à %H:%M:%S"),
            raw_shape=raw_shape,
            current_shape=current_shape,
            health=health,
            audit_log=audit_log,
            total_transformations=len(audit_log),
            validation=validation,
        )

    @classmethod
    def generate_pdf_report(
        cls,
        dataset_name: str,
        raw_shape: List[int],
        current_shape: List[int],
        health: Dict[str, Any],
        audit_log: List[Dict[str, Any]],
        validation: Dict[str, Any],
    ) -> bytes:
        """Generates professional multi-page PDF report using ReportLab."""
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            leftMargin=36,
            rightMargin=36,
            topMargin=40,
            bottomMargin=45
        )

        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=20,
            leading=24,
            textColor=colors.HexColor('#1e293b'),
            spaceAfter=6
        )
        subtitle_style = ParagraphStyle(
            'ReportSubtitle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#64748b'),
            spaceAfter=15
        )
        h2_style = ParagraphStyle(
            'SectionH2',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=13,
            leading=16,
            textColor=colors.HexColor('#0f172a'),
            spaceBefore=14,
            spaceAfter=8
        )
        body_style = ParagraphStyle(
            'Body',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=9,
            leading=12,
            textColor=colors.HexColor('#1e293b')
        )
        table_text = ParagraphStyle(
            'TableText',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=8,
            leading=10,
            textColor=colors.HexColor('#1e293b')
        )
        table_header = ParagraphStyle(
            'TableHeader',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=8,
            leading=10,
            textColor=colors.HexColor('#ffffff')
        )

        story = []

        # Header Title
        story.append(Paragraph("DataPrep Studio — Rapport d'Ingénierie des Données", title_style))
        report_date_str = datetime.datetime.now().strftime("%d/%m/%Y à %H:%M:%S")
        story.append(Paragraph(f"Fichier : <b>{dataset_name}</b> | Rapport généré le {report_date_str}", subtitle_style))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2563eb'), spaceAfter=14))

        # Section 1: Executive Summary
        story.append(Paragraph("1. Résumé Exécutif & Santé Globale", h2_style))
        
        summary_data = [
            [
                Paragraph("<b>Métrique</b>", table_header),
                Paragraph("<b>Valeur Initiale</b>", table_header),
                Paragraph("<b>Valeur Actuelle</b>", table_header),
                Paragraph("<b>Statut</b>", table_header)
            ],
            [
                Paragraph("Nombre de Lignes", table_text),
                Paragraph(str(raw_shape[0]), table_text),
                Paragraph(str(current_shape[0]), table_text),
                Paragraph("Nettoyé", table_text)
            ],
            [
                Paragraph("Nombre de Colonnes", table_text),
                Paragraph(str(raw_shape[1]), table_text),
                Paragraph(str(current_shape[1]), table_text),
                Paragraph("Enrichi / Réduit", table_text)
            ],
            [
                Paragraph("Score de Santé", table_text),
                Paragraph(f"{health.get('score', 0)}/100", table_text),
                Paragraph(f"Grade {health.get('grade', 'N/A')}", table_text),
                Paragraph("Évalué", table_text)
            ],
            [
                Paragraph("Préparation ML", table_text),
                Paragraph("-", table_text),
                Paragraph(validation.get("overall_status", "N/A"), table_text),
                Paragraph("Validé" if validation.get("is_ml_ready") else "Actions Requises", table_text)
            ]
        ]
        
        t_summary = Table(summary_data, colWidths=[140, 110, 110, 160])
        t_summary.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1e293b')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f8fafc'), colors.white]),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(t_summary)
        story.append(Spacer(1, 14))

        # Section 2: Audit Trail
        story.append(Paragraph("2. Journal Exhaustif des Transformations Appliquées", h2_style))
        if audit_log:
            audit_data = [
                [
                    Paragraph("<b>#</b>", table_header),
                    Paragraph("<b>Opération</b>", table_header),
                    Paragraph("<b>Colonne(s)</b>", table_header),
                    Paragraph("<b>Description / Rationale</b>", table_header),
                    Paragraph("<b>Dimensions</b>", table_header)
                ]
            ]
            for idx, entry in enumerate(audit_log, 1):
                cols_str = ", ".join(entry.get("columns", [])) if entry.get("columns") else "Global"
                dim_str = f"{entry.get('rows_before')}x{entry.get('cols_before')} &rarr; {entry.get('rows_after')}x{entry.get('cols_after')}"
                audit_data.append([
                    Paragraph(str(idx), table_text),
                    Paragraph(f"<b>{entry.get('operation')}</b>", table_text),
                    Paragraph(cols_str, table_text),
                    Paragraph(entry.get("description", ""), table_text),
                    Paragraph(dim_str, table_text)
                ])

            t_audit = Table(audit_data, colWidths=[25, 95, 110, 200, 90])
            t_audit.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2563eb')),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f8fafc'), colors.white]),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ]))
            story.append(t_audit)
        else:
            story.append(Paragraph("<i>Aucune transformation appliquée (Dataset original).</i>", body_style))

        story.append(Spacer(1, 14))

        # Section 3: Machine Learning Readiness Checklist
        story.append(Paragraph("3. Matrice de Validation pour le Machine Learning", h2_style))
        checks = validation.get("checks", [])
        if checks:
            val_data = [
                [
                    Paragraph("<b>Critère de Contrôle</b>", table_header),
                    Paragraph("<b>Statut</b>", table_header),
                    Paragraph("<b>Détails & Diagnostic</b>", table_header)
                ]
            ]
            for c in checks:
                status_color = "#16a34a" if c["status"] == "PASS" else ("#f59e0b" if c["status"] == "WARNING" else "#dc2626")
                status_p = Paragraph(f"<font color='{status_color}'><b>{c['status']}</b></font>", table_text)
                val_data.append([
                    Paragraph(f"<b>{c['name']}</b>", table_text),
                    status_p,
                    Paragraph(c.get("message", "") + f" <i>({c.get('details', '')})</i>", table_text)
                ])

            t_val = Table(val_data, colWidths=[160, 70, 290])
            t_val.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f172a')),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f8fafc'), colors.white]),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ]))
            story.append(t_val)

        doc.build(story, canvasmaker=NumberedCanvas)
        return buffer.getvalue()
