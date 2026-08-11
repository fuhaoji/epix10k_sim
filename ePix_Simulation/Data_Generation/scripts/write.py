import os

BASE_DIR = "/sdf/home/d/dhruvshr/SULI2026/ePix_Simulation/Data_Generation"
TARGET_DIRS = [os.path.join(BASE_DIR, "scripts")]
#TARGET_DIRS = [
#    os.path.join(BASE_DIR, "src"),
#    os.path.join(BASE_DIR, "include"),
#    os.path.join(BASE_DIR, "outputs"),
#]

OUTPUT_FILE = "llm_context.txt"

IGNORE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf",
    ".o", ".a", ".so", ".dll", ".exe"
}

IGNORE_FILES = {".DS_Store", "Thumbs.db"}


def build_tree(dirs):
    tree = ["# Codebase Structure", "```"]
    for d in dirs:
        if not os.path.exists(d):
            tree.append(f"[MISSING] {d}")
            continue

        tree.append(f"{d}/")
        for root, _, files in os.walk(d):
            level = root.replace(d, "").count(os.sep)
            indent = " " * 4 * (level + 1)

            if root != d:
                tree.append(f"{' ' * 4 * level}{os.path.basename(root)}/")

            for f in files:
                ext = os.path.splitext(f)[1].lower()
                if f in IGNORE_FILES or ext in IGNORE_EXTENSIONS:
                    continue
                tree.append(f"{indent}{f}")

    tree.append("```")
    tree.append("=" * 60)
    tree.append("")
    return "\n".join(tree)


def main():
    print("Current working directory:", os.getcwd())
    print("Output file:", os.path.abspath(OUTPUT_FILE))
    print()

    for d in TARGET_DIRS:
        print(f"{d} -> {'FOUND' if os.path.exists(d) else 'MISSING'}")

    total_files = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:
        outfile.write(build_tree(TARGET_DIRS))

        for target in TARGET_DIRS:
            dirname = os.path.basename(target)
            outfile.write(f"\n\n{'#' * 20}\n")
            outfile.write(f"# DIRECTORY: {dirname}\n")
            outfile.write(f"# PATH: {target}\n")
            outfile.write(f"{'#' * 20}\n\n")

            if not os.path.exists(target):
                outfile.write(f"[SKIPPED: DIRECTORY NOT FOUND] {target}\n\n")
                print(f"Skipping missing directory: {target}")
                continue

            dir_count = 0
            print(f"\nScanning {dirname}: {target}")

            for root, _, files in os.walk(target):
                for file in files:
                    ext = os.path.splitext(file)[1].lower()
                    if file in IGNORE_FILES or ext in IGNORE_EXTENSIONS:
                        continue

                    file_path = os.path.join(root, file)
                    normalized_path = file_path.replace("\\", "/")

                    try:
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as infile:
                            outfile.write(f'<file path="{normalized_path}">\n')
                            outfile.write(infile.read())
                            outfile.write("\n</file>\n\n")
                            dir_count += 1
                            total_files += 1
                    except Exception as e:
                        print(f"Skipping {normalized_path}: {e}")

            print(f"  Added {dir_count} files from {dirname}")
            outfile.write(f"\n# End of directory: {dirname}\n\n")

    print(f"\nDone. Total files written: {total_files}")
    print(f"Saved to: {os.path.abspath(OUTPUT_FILE)}")


if __name__ == "__main__":
    main()