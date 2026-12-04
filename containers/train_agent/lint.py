import sys

from pyflakes import api, messages


class Names:
    def __init__(self):
        self.rows = []

    def unexpectedError(self, filename, message):
        self.rows.append(f"{filename}: {message}")

    def syntaxError(self, filename, message, lineno, offset, text):
        self.rows.append(f"{filename}:{lineno}: syntax error: {message}")

    def flake(self, message):
        if isinstance(message, messages.UndefinedName):
            self.rows.append(f"{message.filename}:{message.lineno}: undefined name '{message.message_args[0]}'")


def main():
    names = Names()
    for path in sys.argv[1:]:
        api.checkPath(path, names)
    print("\n".join(dict.fromkeys(names.rows)))


if __name__ == "__main__":
    main()
