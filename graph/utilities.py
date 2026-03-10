def multiline_input(prompt: str) -> str:
    """
    Capture multi-line user query.
    Stops when user presses Enter twice.
    """
    print(prompt)
    print("(Press Enter twice to finish)\n")

    lines = []
    empty_count = 0

    while True:
        line = input()

        if line.strip() == "":
            empty_count += 1
            if empty_count == 2:
                break
        else:
            empty_count = 0

        lines.append(line)

    return "\n".join(lines).strip()
