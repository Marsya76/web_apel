import pathlib
for p in list(pathlib.Path("model").glob("*_meta.json")) + list(pathlib.Path("runs").rglob("*.json")):
    b = p.read_bytes()
    try:
        b.decode("utf-8")
    except UnicodeDecodeError:
        p.write_bytes(b.decode("cp1252").encode("utf-8"))
        print("diperbaiki:", p)