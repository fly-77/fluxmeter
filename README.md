# Sample and fluxmeter model

Hot-finger / cold-finger conductivity cell: gas conduction by random walks, radiation by ray tracing.

## Run from source
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python app.py

## Build a standalone program
    pip install pyinstaller
    pyinstaller --noconfirm --onedir --name fluxmeter --add-data "index.html:." --collect-data docx app.py
    ./dist/fluxmeter/fluxmeter

On Windows use `;` instead of `:` in `--add-data` ("index.html;.").
