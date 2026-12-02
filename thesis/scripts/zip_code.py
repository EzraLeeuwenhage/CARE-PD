import zipfile
from pathlib import Path

def create_code_zip():
    # Base thesis directory and output zip path
    thesis_dir = Path("thesis")
    output_zip = thesis_dir / "code.zip"
    
    # Folders inside thesis/ to include
    folders_to_zip = ["src", "configs", "experiments"]
    
    print(f"Zipping code folders into: {output_zip.resolve()}")
    
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
        for folder_name in folders_to_zip:
            folder_path = thesis_dir / folder_name
            
            if not folder_path.exists():
                print(f"  [Skipped] {folder_name}/ (Directory not found at {folder_path})")
                continue
                
            file_count = 0
            for file_path in folder_path.rglob("*"):
                # Ignore subdirectories, hidden files (e.g. .DS_Store), and python cache
                if file_path.is_file() and not file_path.name.startswith(".") and "__pycache__" not in file_path.parts:
                    # Save relative to thesis/ (e.g. src/model.py) so unzipping in thesis/ extracts directly
                    arcname = file_path.relative_to(thesis_dir)
                    zipf.write(file_path, arcname)
                    file_count += 1
                    
            print(f"  [Added] {folder_name}/ ({file_count} files)")

    print(f"\nSuccessfully generated {output_zip.name}!")

if __name__ == "__main__":
    create_code_zip()