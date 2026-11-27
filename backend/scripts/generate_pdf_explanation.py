"""Convert docs/backend_explanation.html into RoadTwin_GAN_Backend_Code_Explanation.pdf using Edge headless."""

import base64
import subprocess
from pathlib import Path

DOCS_DIR = Path(r"C:\Users\brown\.gemini\antigravity\scratch\RoadTwin-GAN\docs")
HTML_PATH = DOCS_DIR / "backend_explanation.html"
COMPILED_HTML_PATH = DOCS_DIR / "backend_explanation_compiled.html"
PDF_PATH = DOCS_DIR / "RoadTwin_GAN_Backend_Code_Explanation.pdf"
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PLOTS_DIR = Path(r"C:\Users\brown\.gemini\antigravity\scratch\RoadTwin-GAN\backend\artifacts\plots")


def get_image_base64(path: Path) -> str:
    if path.exists():
        data = path.read_bytes()
        return "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    return ""


metrics_plot_b64 = get_image_base64(PLOTS_DIR / "metrics_comparison.png")
cm_plot_b64 = get_image_base64(PLOTS_DIR / "confusion_matrices.png")

html_text = HTML_PATH.read_text(encoding="utf-8")

metrics_tag = (
    f'<img class="plot-img" src="{metrics_plot_b64}" alt="Metrics Comparison" />'
    if metrics_plot_b64
    else "<p><em>Plot available in artifacts/plots/metrics_comparison.png</em></p>"
)
cm_tag = (
    f'<img class="plot-img" src="{cm_plot_b64}" alt="Confusion Matrix" />'
    if cm_plot_b64
    else "<p><em>Plot available in artifacts/plots/confusion_matrices.png</em></p>"
)

html_text = html_text.replace("<!-- METRICS_PLOT_PLACEHOLDER -->", metrics_tag)
html_text = html_text.replace("<!-- CM_PLOT_PLACEHOLDER -->", cm_tag)

COMPILED_HTML_PATH.write_text(html_text, encoding="utf-8")

cmd = [
    EDGE_EXE,
    "--headless=new",
    "--disable-gpu",
    "--no-sandbox",
    f"--print-to-pdf={PDF_PATH}",
    str(COMPILED_HTML_PATH),
]

res = subprocess.run(cmd, capture_output=True, text=True)
print(f"Edge process exited with code: {res.returncode}")
if PDF_PATH.exists():
    size_kb = round(PDF_PATH.stat().st_size / 1024, 1)
    print(f"SUCCESS: Generated PDF at {PDF_PATH} ({size_kb} KB)")
else:
    print(f"ERROR: {res.stderr}")
