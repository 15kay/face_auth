import customtkinter as ctk
from tkinter import messagebox
import auth_engine

# Set the look and feel
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class FaceAuthApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Biometric Secure Portal")
        self.geometry("400x300")

        # Title Label
        self.label = ctk.CTkLabel(self, text="Face Recognition System", font=("Roboto", 24))
        self.label.pack(pady=30)

        # Username Input
        self.username_entry = ctk.CTkEntry(self, placeholder_text="Enter Username", width=250)
        self.username_entry.pack(pady=10)

        # Buttons
        self.reg_button = ctk.CTkButton(self, text="Register New Face", command=self.handle_register)
        self.reg_button.pack(pady=10)

        self.login_button = ctk.CTkButton(self, text="Face Login", command=self.handle_login, fg_color="#2ecc71", hover_color="#27ae60")
        self.login_button.pack(pady=10)

    def handle_register(self):
        name = self.username_entry.get().strip().lower()
        if not name:
            messagebox.showwarning("Input Error", "Please enter a username first!")
            return
        
        # Call the camera logic from auth_engine
        encoding, _ = auth_engine.capture_face_ui(mode="Registration")
        
        if encoding is not None:
            auth_engine.save_user(name, encoding)
            messagebox.showinfo("Success", f"User {name} registered successfully!")
        else:
            messagebox.showerror("Failed", "Registration cancelled or no face detected.")

    def handle_login(self):
        name = self.username_entry.get().strip().lower()
        if not name:
            messagebox.showwarning("Input Error", "Please enter your username!")
            return

        stored_encoding = auth_engine.load_user_encoding(name)
        if stored_encoding is None:
            messagebox.showerror("Error", "User not found in database.")
            return

        # Call camera logic for verification
        _, is_verified = auth_engine.capture_face_ui(mode="Login", stored_encoding=stored_encoding)

        if is_verified:
            messagebox.showinfo("Welcome", f"Access Granted! Welcome, {name.capitalize()}.")
        else:
            messagebox.showerror("Denied", "Face not recognized. Access Denied.")

if __name__ == "__main__":
    app = FaceAuthApp()
    app.mainloop()