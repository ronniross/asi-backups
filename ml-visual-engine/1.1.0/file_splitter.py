import os
import math
import glob
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

BUFFER_SIZE = 1024 * 1024 * 4  # 4 MB read/write buffer

class FileSplitterMergerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Archive Splitter & Merger")
        self.root.geometry("520x460")
        self.root.resizable(False, False)

        # Style setup
        style = ttk.Style()
        style.theme_use("clam")

        self.create_widgets()

    def create_widgets(self):
        # ==================== SPLIT SECTION ====================
        split_frame = ttk.LabelFrame(self.root, text=" Split Archive ", padding=15)
        split_frame.pack(fill="x", padx=15, pady=10)

        # File Selection
        ttk.Label(split_frame, text="Target File (.zip, .rar, etc.):").grid(row=0, column=0, sticky="w", pady=2)
        self.split_path_var = tk.StringVar()
        self.split_entry = ttk.Entry(split_frame, textvariable=self.split_path_var, width=42)
        self.split_entry.grid(row=1, column=0, padx=(0, 5), pady=2)
        ttk.Button(split_frame, text="Browse...", command=self.browse_split_file).grid(row=1, column=1)

        # Mode Selection (Radio buttons)
        self.mode_var = tk.StringVar(value="size")
        mode_frame = ttk.Frame(split_frame)
        mode_frame.grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 2))

        self.radio_size = ttk.Radiobutton(mode_frame, text="Max size per part (MB)", variable=self.mode_var, value="size", command=self.update_labels)
        self.radio_size.pack(side="left", padx=(0, 15))
        
        self.radio_count = ttk.Radiobutton(mode_frame, text="Divide into X parts", variable=self.mode_var, value="count", command=self.update_labels)
        self.radio_count.pack(side="left")

        # Input Value
        self.input_label = ttk.Label(split_frame, text="Part Size (MB):")
        self.input_label.grid(row=3, column=0, sticky="w", pady=(5, 2))
        
        self.value_var = tk.StringVar(value="25")
        self.value_entry = ttk.Entry(split_frame, textvariable=self.value_var, width=15)
        self.value_entry.grid(row=4, column=0, sticky="w")

        # Split Action Button
        self.split_btn = ttk.Button(split_frame, text="Split File", command=self.run_split)
        self.split_btn.grid(row=5, column=0, columnspan=2, pady=(15, 0))

        # ==================== MERGE SECTION ====================
        merge_frame = ttk.LabelFrame(self.root, text=" Merge / Unite Archive ", padding=15)
        merge_frame.pack(fill="x", padx=15, pady=10)

        ttk.Label(merge_frame, text="Select Part 1 of the split file (*.part001):").grid(row=0, column=0, sticky="w", pady=2)
        self.merge_path_var = tk.StringVar()
        self.merge_entry = ttk.Entry(merge_frame, textvariable=self.merge_path_var, width=42)
        self.merge_entry.grid(row=1, column=0, padx=(0, 5), pady=2)
        ttk.Button(merge_frame, text="Browse...", command=self.browse_merge_file).grid(row=1, column=1)

        # Merge Action Button
        self.merge_btn = ttk.Button(merge_frame, text="Unite / Recombine File", command=self.run_merge)
        self.merge_btn.grid(row=2, column=0, columnspan=2, pady=(15, 0))

        # Status
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status_var, font=("Arial", 9, "italic")).pack(side="bottom", pady=5)

    def update_labels(self):
        if self.mode_var.get() == "size":
            self.input_label.config(text="Part Size (MB):")
        else:
            self.input_label.config(text="Number of Parts:")

    def browse_split_file(self):
        filename = filedialog.askopenfilename(
            title="Select Archive or File to Split",
            filetypes=[("Archives & All Files", "*.*")]
        )
        if filename:
            self.split_path_var.set(filename)

    def browse_merge_file(self):
        filename = filedialog.askopenfilename(
            title="Select the First Part (.part001 or .part1)",
            filetypes=[("Split Part Files", "*.part*"), ("All Files", "*.*")]
        )
        if filename:
            self.merge_path_var.set(filename)

    def run_split(self):
        file_path = self.split_path_var.get().strip()
        val_str = self.value_var.get().strip()

        if not os.path.isfile(file_path):
            messagebox.showerror("Error", "Please select a valid file to split.")
            return

        try:
            val = float(val_str)
            if val <= 0:
                raise ValueError()
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid positive number.")
            return

        total_size = os.path.getsize(file_path)
        mode = self.mode_var.get()

        if mode == "size":
            part_size = int(val * 1024 * 1024)
            num_parts = math.ceil(total_size / part_size)
        else:
            num_parts = int(val)
            part_size = math.ceil(total_size / num_parts)

        if num_parts <= 1:
            messagebox.showwarning("Notice", "The settings would result in only 1 part. Split cancelled.")
            return

        self.status_var.set(f"Splitting into {num_parts} parts...")
        self.root.update_idletasks()

        try:
            with open(file_path, "rb") as src:
                for part_num in range(1, num_parts + 1):
                    part_filename = f"{file_path}.part{part_num:03d}"
                    bytes_written = 0
                    with open(part_filename, "wb") as dest:
                        while bytes_written < part_size:
                            to_read = min(BUFFER_SIZE, part_size - bytes_written)
                            chunk = src.read(to_read)
                            if not chunk:
                                break
                            dest.write(chunk)
                            bytes_written += len(chunk)

            self.status_var.set("Ready.")
            messagebox.showinfo("Success", f"File split successfully into {num_parts} parts!\nSaved in the same folder.")
        except Exception as e:
            self.status_var.set("Error occurred.")
            messagebox.showerror("Error", f"An error occurred while splitting:\n{str(e)}")

    def run_merge(self):
        first_part_path = self.merge_path_var.get().strip()
        if not os.path.isfile(first_part_path):
            messagebox.showerror("Error", "Please select the first part file.")
            return

        # Check if the file has a .part suffix
        match = re.search(r'^(.*)\.part\d+$', first_part_path)
        if not match:
            messagebox.showerror("Error", "Selected file doesn't follow the '.part001' pattern.")
            return

        base_file_path = match.group(1)
        folder = os.path.dirname(first_part_path)
        base_name = os.path.basename(base_file_path)

        # Find all corresponding parts
        pattern = os.path.join(folder, f"{base_name}.part*")
        parts = sorted(glob.glob(pattern))

        if not parts:
            messagebox.showerror("Error", "No related parts found in the folder.")
            return

        # Output file destination
        out_path = base_file_path
        if os.path.exists(out_path):
            # Prompt user to avoid accidental overwrite
            if not messagebox.askyesno("File Exists", f"'{os.path.basename(out_path)}' already exists. Overwrite?"):
                return

        self.status_var.set(f"Merging {len(parts)} parts...")
        self.root.update_idletasks()

        try:
            with open(out_path, "wb") as dest:
                for part_file in parts:
                    with open(part_file, "rb") as src:
                        while True:
                            chunk = src.read(BUFFER_SIZE)
                            if not chunk:
                                break
                            dest.write(chunk)

            self.status_var.set("Ready.")
            messagebox.showinfo("Success", f"Recombined {len(parts)} parts successfully into:\n{out_path}")
        except Exception as e:
            self.status_var.set("Error occurred.")
            messagebox.showerror("Error", f"An error occurred while merging:\n{str(e)}")


if __name__ == "__main__":
    root = tk.Tk()
    app = FileSplitterMergerApp(root)
    root.mainloop()