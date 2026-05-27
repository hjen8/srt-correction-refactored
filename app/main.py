"""
main.py — 專案啟動進入點
負責匯入 UI 並啟動 Gradio。
"""
import argparse
from app.ui.app import build_ui, CUSTOM_CSS, DARKMODE_JS
import gradio as gr

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args()

    app = build_ui()
    app.launch(
        server_name="127.0.0.1",
        server_port=args.server_port,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        js=DARKMODE_JS,
    )

if __name__ == "__main__":
    main()
