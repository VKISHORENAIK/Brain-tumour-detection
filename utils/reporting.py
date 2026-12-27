"""PDF export helpers for actual analysis results."""
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from utils.model import CLASS_NAMES


def create_analysis_pdf(result: dict) -> bytes:
    """Create a two-page PDF using only the supplied model result and images."""
    output = BytesIO()
    with PdfPages(output) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        fig.text(0.08, 0.95, "Brain MRI Analysis Report", fontsize=21, weight="bold", color="#12253b")
        fig.text(0.08, 0.92, "Educational model output · Not a clinical diagnosis", fontsize=10, color="#64758a")
        fig.text(0.08, 0.875, f"Generated: {result.get('created_at', '—')}", fontsize=9, color="#64758a")
        fig.text(0.08, 0.83, "Predicted category", fontsize=10, color="#64758a")
        fig.text(0.08, 0.79, result["label"], fontsize=23, weight="bold", color="#147d78")
        fig.text(0.53, 0.83, "Model confidence", fontsize=10, color="#64758a")
        fig.text(0.53, 0.79, f"{float(result['confidence']):.1%}", fontsize=23, weight="bold", color="#147d78")
        fig.text(0.08, 0.745, "This score is the model's softmax output, not a clinically calibrated probability.", fontsize=9, color="#34495e")
        ax1 = fig.add_axes([0.08, 0.40, 0.39, 0.30])
        ax2 = fig.add_axes([0.53, 0.40, 0.39, 0.30])
        ax1.imshow(result["image"]); ax1.set_title("Original image", fontsize=11); ax1.axis("off")
        ax2.imshow(result["overlay"]); ax2.set_title("Grad-CAM · not segmentation", fontsize=11); ax2.axis("off")
        fig.text(0.08, 0.35, "Visual explanation", fontsize=12, weight="bold", color="#12253b")
        fig.text(0.08, 0.32, f"Warmer regions contributed more to the {result['label']} class score. The heatmap is coarse and does not show tumour boundaries.", fontsize=9, wrap=True, color="#34495e")
        fig.text(0.08, 0.25, "General information", fontsize=12, weight="bold", color="#12253b")
        general_info = {
            "Glioma": "Gliomas arise from glial cells in the brain or spinal cord. Their behavior varies widely and requires specialist diagnosis.",
            "Meningioma": "Meningiomas arise from membranes surrounding the brain and spinal cord. Clinical assessment determines their significance.",
            "Pituitary": "Pituitary tumours arise in or around the pituitary gland. Assessment may include imaging, hormone testing, and specialist review.",
            "No Tumour": "The model's closest class is No Tumour. This result does not rule out disease or other abnormalities.",
        }
        fig.text(0.08, 0.22, general_info[result["label"]], fontsize=9, wrap=True, color="#34495e")
        fig.text(0.08, 0.12, "Precaution: Do not use this output for treatment decisions. A 'No Tumour' result cannot exclude disease.", fontsize=9, wrap=True, color="#664c12")
        fig.text(0.08, 0.075, "Consult a qualified medical professional or radiologist for interpretation of medical imaging.", fontsize=9, weight="bold", color="#12253b")
        fig.text(0.08, 0.035, "Educational project only · Not a medical device or diagnostic service", fontsize=8, color="#64758a")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        fig.text(0.08, 0.95, "Model output details", fontsize=20, weight="bold", color="#12253b")
        fig.text(0.08, 0.91, "Class scores are shown exactly as returned by the saved model.", fontsize=10, color="#64758a")
        y = 0.84
        for name, score in zip(CLASS_NAMES, result["scores"]):
            fig.text(0.10, y, name, fontsize=11, color="#213347")
            fig.text(0.88, y, f"{float(score):.2%}", fontsize=11, ha="right", color="#213347")
            fig.add_artist(plt.Line2D([0.10, 0.88], [y - 0.012, y - 0.012], color="#dce5eb", linewidth=0.8))
            y -= 0.065
        fig.text(0.08, 0.52, "Limitations", fontsize=13, weight="bold", color="#12253b")
        limitations = [
            "The model is not clinically validated and has no reliable out-of-distribution detector.",
            "Image quality checks cannot confirm that an image is an MRI.",
            "Grad-CAM is a coarse model explanation, not tumour segmentation.",
            "A low score or No Tumour result cannot rule out disease.",
            "No medication or dosage recommendation is provided.",
        ]
        fig.text(0.10, 0.48, "\n".join(f"• {item}" for item in limitations), fontsize=10, linespacing=1.8, color="#34495e", va="top")
        fig.text(0.08, 0.19, "Medical disclaimer", fontsize=13, weight="bold", color="#12253b")
        fig.text(0.08, 0.15,
                 "This educational report is not a diagnosis or a substitute for professional medical advice. Please consult a qualified medical professional or radiologist.",
                 fontsize=10, wrap=True, color="#664c12")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    return output.getvalue()
