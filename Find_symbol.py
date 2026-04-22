from pathlib import Path

file_path = Path("Functions.py")  # change if needed

with open(file_path, "rb") as f:
    data = f.read()

# example: position you already found
pos = 7675

before = data[:pos]

# line = count of '\n' before the position + 1
line_number = before.count(b"\n") + 1
# column = offset since the last '\n'
col_number = pos - (before.rfind(b"\n") + 1)

print(f"Byte at position {pos} is on line {line_number}, column {col_number}")