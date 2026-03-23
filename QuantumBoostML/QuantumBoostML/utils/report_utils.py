"""
PDF Report Generation using ReportLab
"""
import os
import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, HRFlowable, KeepTogether)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.platypus import Image as RLImage


REPORTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'reports')
os.makedirs(REPORTS_DIR, exist_ok=True)


def generate_pdf_report(patient_data, prediction, chart_paths=None):
    """
    Generate a professional PDF report for a patient prediction.
    Returns: file path of generated PDF
    """
    patient_id = patient_data.get('Patient_ID') or patient_data.get('patient_id') or 'UNKNOWN'
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"report_{patient_id}_{timestamp}.pdf"
    filepath = os.path.join(REPORTS_DIR, filename)

    doc = SimpleDocTemplate(
        filepath,
        pagesize=A4,
        leftMargin=2*cm,
        rightMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm,
    )

    styles = getSampleStyleSheet()
    story = []

    # ── Styles ──────────────────────────────────────────────────────────────
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Title'],
        fontSize=22,
        textColor=colors.HexColor('#1e40af'),
        spaceAfter=4,
        fontName='Helvetica-Bold',
    )
    subtitle_style = ParagraphStyle(
        'Subtitle',
        parent=styles['Normal'],
        fontSize=11,
        textColor=colors.HexColor('#6b7280'),
        spaceAfter=10,
        fontName='Helvetica',
    )
    section_style = ParagraphStyle(
        'Section',
        parent=styles['Heading2'],
        fontSize=13,
        textColor=colors.HexColor('#1e3a8a'),
        spaceBefore=14,
        spaceAfter=6,
        fontName='Helvetica-Bold',
    )
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.HexColor('#374151'),
        spaceAfter=4,
        fontName='Helvetica',
        leading=14,
    )

    # ── Header ───────────────────────────────────────────────────────────────
    story.append(Paragraph("QuantumBoostML", title_style))
    story.append(Paragraph("AI-Based Healthcare Patient Risk Assessment Report", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#1e40af')))
    story.append(Spacer(1, 8))

    # Report metadata
    meta_data = [
        ['Report Generated:', datetime.now().strftime('%B %d, %Y %I:%M %p')],
        ['Patient ID:', str(patient_id)],
        ['Report Type:', 'AI Risk Prediction Report'],
        ['System:', 'QuantumBoostML v1.0'],
    ]
    meta_table = Table(meta_data, colWidths=[4*cm, 12*cm])
    meta_table.setStyle(TableStyle([
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,0), (-1,-1), 9),
        ('TEXTCOLOR', (0,0), (0,-1), colors.HexColor('#6b7280')),
        ('TEXTCOLOR', (1,0), (1,-1), colors.HexColor('#111827')),
        ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 12))

    # ── Risk Summary Banner ───────────────────────────────────────────────────
    risk_level = prediction.get('risk_level', 'Unknown')
    confidence = prediction.get('confidence', 0)
    risk_colors_map = {
        'High': (colors.HexColor('#fef2f2'), colors.HexColor('#ef4444')),
        'Medium': (colors.HexColor('#fffbeb'), colors.HexColor('#f59e0b')),
        'Low': (colors.HexColor('#f0fdf4'), colors.HexColor('#22c55e')),
    }
    bg_color, fg_color = risk_colors_map.get(risk_level, (colors.lightgrey, colors.black))

    risk_style = ParagraphStyle(
        'Risk',
        parent=styles['Normal'],
        fontSize=16,
        textColor=fg_color,
        fontName='Helvetica-Bold',
        alignment=TA_CENTER,
    )
    risk_sub_style = ParagraphStyle(
        'RiskSub',
        parent=styles['Normal'],
        fontSize=11,
        textColor=fg_color,
        fontName='Helvetica',
        alignment=TA_CENTER,
    )

    risk_content = [
        [Paragraph(f"RISK LEVEL: {risk_level.upper()}", risk_style)],
        [Paragraph(f"Prediction Confidence: {confidence:.1f}%", risk_sub_style)],
    ]
    risk_table = Table(risk_content, colWidths=[16*cm])
    risk_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), bg_color),
        ('ROUNDEDCORNERS', [6]),
        ('BOX', (0,0), (-1,-1), 1.5, fg_color),
        ('TOPPADDING', (0,0), (-1,-1), 10),
        ('BOTTOMPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(risk_content[0][0])
    story.append(risk_table)
    story.append(Spacer(1, 12))

    # ── Patient Details ────────────────────────────────────────────────────────
    story.append(Paragraph("Patient Details", section_style))
    patient_rows = []
    skip_keys = {'_sa_instance_state'}
    for key, val in patient_data.items():
        if key in skip_keys:
            continue
        patient_rows.append([
            Paragraph(str(key).replace('_', ' ').title(), ParagraphStyle(
                'cell_key', parent=styles['Normal'], fontSize=9,
                fontName='Helvetica-Bold', textColor=colors.HexColor('#374151')
            )),
            Paragraph(str(round(float(val), 3) if _is_num(val) else val), body_style)
        ])

    if patient_rows:
        # Split into two columns
        left = patient_rows[:len(patient_rows)//2 + len(patient_rows)%2]
        right = patient_rows[len(patient_rows)//2 + len(patient_rows)%2:]
        max_rows = max(len(left), len(right))
        while len(left) < max_rows:
            left.append(['', ''])
        while len(right) < max_rows:
            right.append(['', ''])
        combined = [[l[0], l[1], r[0], r[1]] for l, r in zip(left, right)]
        pt = Table(combined, colWidths=[4*cm, 4*cm, 4*cm, 4*cm])
        pt.setStyle(TableStyle([
            ('FONTSIZE', (0,0), (-1,-1), 9),
            ('ROWBACKGROUNDS', (0,0), (-1,-1), [colors.HexColor('#f9fafb'), colors.white]),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('LEFTPADDING', (0,0), (-1,-1), 6),
            ('GRID', (0,0), (-1,-1), 0.3, colors.HexColor('#e5e7eb')),
        ]))
        story.append(pt)

    story.append(Spacer(1, 12))

    # ── Top Risk Factors ───────────────────────────────────────────────────────
    story.append(Paragraph("Top Contributing Risk Factors", section_style))
    reasons = prediction.get('top_reasons', [])
    if reasons:
        reason_rows = [['Feature', 'Patient Value', 'Importance (%)']]
        for r in reasons:
            reason_rows.append([
                r.get('feature', ''),
                str(r.get('value', '')),
                f"{r.get('importance', 0):.1f}%",
            ])
        rt = Table(reason_rows, colWidths=[6*cm, 5*cm, 5*cm])
        rt.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1e3a8a')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,-1), 9),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#eff6ff'), colors.white]),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dbeafe')),
            ('TOPPADDING', (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('LEFTPADDING', (0,0), (-1,-1), 8),
        ]))
        story.append(rt)

    story.append(Spacer(1, 12))

    # ── Diet Recommendations ──────────────────────────────────────────────────
    story.append(Paragraph("Diet & Lifestyle Recommendations", section_style))
    diets = prediction.get('diet_recommendations', [])
    for i, rec in enumerate(diets, 1):
        story.append(Paragraph(f"  {i}. {rec}", body_style))

    story.append(Spacer(1, 12))

    # ── Charts ─────────────────────────────────────────────────────────────────
    if chart_paths:
        story.append(Paragraph("Visualizations", section_style))
        for cp in chart_paths:
            if cp and os.path.exists(cp):
                try:
                    img = RLImage(cp, width=14*cm, height=7*cm)
                    story.append(img)
                    story.append(Spacer(1, 8))
                except Exception:
                    pass

    # ── Footer ─────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e5e7eb')))
    footer_style = ParagraphStyle(
        'Footer', parent=styles['Normal'], fontSize=8,
        textColor=colors.HexColor('#9ca3af'), alignment=TA_CENTER
    )
    story.append(Paragraph(
        "This report is AI-generated for informational purposes only. "
        "It does not replace professional medical advice. | QuantumBoostML © 2025",
        footer_style
    ))

    doc.build(story)
    return filepath, filename


def _is_num(val):
    try:
        float(val)
        return True
    except (TypeError, ValueError):
        return False
