"""
Generate comprehensive PDF report
"""

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from pathlib import Path
import json
from datetime import datetime


class ReportGenerator:
    """Generate PDF report for IDS evaluation"""
    
    def __init__(self, eval_dir='evaluation'):
        self.eval_dir = Path(eval_dir)
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _setup_custom_styles(self):
        """Setup custom paragraph styles"""
        self.title_style = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#2E86AB'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        )
        
        self.heading_style = ParagraphStyle(
            'CustomHeading',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#A23B72'),
            spaceAfter=12,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        )
    
    def generate_report(self):
        """Generate complete PDF report"""
        print("Generating PDF report...")
        
        pdf_path = self.eval_dir / 'final_combined_report.pdf'
        doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
        story = []
        
        # Title
        title = Paragraph("Hybrid Machine Learning-Based<br/>Intrusion Detection System", self.title_style)
        story.append(title)
        story.append(Spacer(1, 0.2*inch))
        
        subtitle = Paragraph(
            f"<b>Random Forest + Isolation Forest</b><br/>CICIDS2017 Dataset<br/>{datetime.now().strftime('%B %d, %Y')}",
            self.styles['Normal']
        )
        story.append(subtitle)
        story.append(Spacer(1, 0.5*inch))
        
        # Executive Summary
        story.append(Paragraph("Executive Summary", self.heading_style))
        summary_text = """
        This report presents a comprehensive evaluation of a hybrid intrusion detection system
        that combines supervised learning (Random Forest) for known attack detection and
        unsupervised learning (Isolation Forest) for unknown attack detection. The system
        was trained and evaluated on the CICIDS2017 dataset containing various network attack types.
        """
        story.append(Paragraph(summary_text, self.styles['Normal']))
        story.append(Spacer(1, 0.3*inch))
        
        # Model Comparison Table
        story.append(Paragraph("Model Performance Comparison", self.heading_style))
        story.append(self._create_comparison_table())
        story.append(Spacer(1, 0.3*inch))
        
        # Add comparison plot
        if (self.eval_dir / 'model_comparison.png').exists():
            story.append(Image(str(self.eval_dir / 'model_comparison.png'), width=6*inch, height=4.5*inch))
        story.append(PageBreak())
        
        # Random Forest Results
        story.append(Paragraph("Random Forest Classifier Results", self.heading_style))
        story.append(Paragraph("Supervised learning for known attack detection", self.styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
        
        if (self.eval_dir / 'rf_confusion_matrix.png').exists():
            story.append(Image(str(self.eval_dir / 'rf_confusion_matrix.png'), width=5*inch, height=4*inch))
        story.append(PageBreak())
        
        # Isolation Forest Results
        story.append(Paragraph("Isolation Forest Results", self.heading_style))
        story.append(Paragraph("Unsupervised learning for anomaly detection", self.styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
        
        if (self.eval_dir / 'if_confusion_matrix.png').exists():
            story.append(Image(str(self.eval_dir / 'if_confusion_matrix.png'), width=5*inch, height=4*inch))
        story.append(Spacer(1, 0.2*inch))
        
        if (self.eval_dir / 'anomaly_score_distribution.png').exists():
            story.append(Image(str(self.eval_dir / 'anomaly_score_distribution.png'), width=5*inch, height=2.5*inch))
        story.append(PageBreak())
        
        # SMOTE Visualization
        story.append(Paragraph("Data Preprocessing", self.heading_style))
        story.append(Paragraph("Class distribution before and after SMOTE", self.styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
        
        if (self.eval_dir / 'class_distribution_before_smote.png').exists():
            story.append(Image(str(self.eval_dir / 'class_distribution_before_smote.png'), width=5*inch, height=2.5*inch))
        story.append(Spacer(1, 0.2*inch))
        
        if (self.eval_dir / 'class_distribution_after_smote.png').exists():
            story.append(Image(str(self.eval_dir / 'class_distribution_after_smote.png'), width=5*inch, height=2.5*inch))
        story.append(PageBreak())
        
        # Conclusions
        story.append(Paragraph("Conclusions", self.heading_style))
        conclusion_text = """
        The hybrid approach successfully combines the strengths of both supervised and unsupervised
        learning methods. Random Forest provides accurate classification of known attack types,
        while Isolation Forest detects anomalies that may represent unknown or zero-day attacks.
        This dual-layer defense mechanism enhances the overall security posture of the system.
        """
        story.append(Paragraph(conclusion_text, self.styles['Normal']))
        
        # Build PDF
        doc.build(story)
        print(f"Report generated: {pdf_path}")
    
    def _create_comparison_table(self):
        """Create comparison table"""
        try:
            # Load metrics
            with open(self.eval_dir / 'rf_metrics.json', 'r') as f:
                rf = json.load(f)
            with open(self.eval_dir / 'if_metrics.json', 'r') as f:
                if_m = json.load(f)
            with open(self.eval_dir / 'hybrid_metrics.json', 'r') as f:
                hybrid = json.load(f)
            
            data = [
                ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'FPR'],
                ['Random Forest', f"{rf['accuracy']:.4f}", f"{rf['precision']:.4f}", 
                 f"{rf['recall']:.4f}", f"{rf['f1_score']:.4f}", f"{rf['false_positive_rate']:.4f}"],
                ['Isolation Forest', f"{if_m['accuracy']:.4f}", f"{if_m['precision']:.4f}",
                 f"{if_m['recall']:.4f}", f"{if_m['f1_score']:.4f}", f"{if_m['false_positive_rate']:.4f}"],
                ['Hybrid (RF+IF)', f"{hybrid['accuracy']:.4f}", f"{hybrid['precision']:.4f}",
                 f"{hybrid['recall']:.4f}", f"{hybrid['f1_score']:.4f}", f"{hybrid['false_positive_rate']:.4f}"]
            ]
        except:
            data = [
                ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'FPR'],
                ['Random Forest', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A'],
                ['Isolation Forest', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A'],
                ['Hybrid (RF+IF)', 'N/A', 'N/A', 'N/A', 'N/A', 'N/A']
            ]
        
        table = Table(data, colWidths=[2*inch, 1*inch, 1*inch, 1*inch, 1*inch, 1*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2E86AB')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
        ]))
        
        return table


if __name__ == '__main__':
    generator = ReportGenerator()
    generator.generate_report()
