import os

base_folder = "dd"

# Create base folder if it doesn't exist
os.makedirs(base_folder, exist_ok=True)

# Create folders 1 to 25
for i in range(1, 26):
    folder_path = os.path.join(base_folder, str(i))
    os.makedirs(folder_path, exist_ok=True)

print("Folders created successfully.")