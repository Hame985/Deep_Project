# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gui_core import ENGINE, widget_html


def _analyze(text, model):
    from IPython.display import JSON

    return JSON(ENGINE.analyze(text, model))


def launch():
    from google.colab import output
    from IPython.display import HTML, display

    output.register_callback("sa_analyze", _analyze)
    display(HTML(widget_html(ENGINE.models())))
