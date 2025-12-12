from cyclopts import App

from faim_table_tools.main import consolidate_tables

app = App()

app.command(consolidate_tables)

def main():
    app()
