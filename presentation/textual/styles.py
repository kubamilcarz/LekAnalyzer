APP_CSS = """
Screen {
    layout: vertical;
    background: #0b1220;
    color: #e5e7eb;
}

#input_shell {
    dock: bottom;
    height: 9;
    border-top: solid #2b3646;
    background: #121a28;
    padding: 0 1 1 1;
}

#context_bar {
    height: 1;
    color: #e5e7eb;
    background: #111827;
    content-align: left middle;
    padding: 0 1;
}

#status_bar {
    height: 2;
    color: #dbeafe;
    background: #1f2937;
    content-align: left top;
    padding: 0 1;
}

#input_row {
    height: 5;
}

#prompt_marker {
    width: 3;
    content-align: center middle;
    color: #a5b4cc;
    background: #2d3644;
    border-left: round #47566d;
    border-top: round #47566d;
    border-bottom: round #47566d;
}

#input_field {
    height: 5;
    border-right: round #47566d;
    border-top: round #47566d;
    border-bottom: round #47566d;
    background: #2d3644;
    color: #f8fafc;
    padding: 0 1;
}

#suggestions {
    dock: bottom;
    height: 8;
    border: round #3b4557;
    background: #1a2230;
    color: #cbd5e1;
    padding: 0 1;
    overflow-y: auto;
    offset: 0 -9;
    display: none;
}

#suggestions_body {
    width: 100%;
}

#content {
    height: 1fr;
    overflow-y: auto;
    padding: 1 2;
}

#fun_spinner {
    height: 1;
    content-align: center middle;
}

#selectable_output {
    height: 16;
    border: round #3b4557;
    background: #1a2230;
    color: #e5e7eb;
    margin: 1 0;
}

#selectable_hint {
    color: #93c5fd;
}
"""
