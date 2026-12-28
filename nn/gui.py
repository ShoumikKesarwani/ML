import os
import threading
import tkinter as tk
from tkinter import ttk
import torch
import torch.nn as nn


class CuberBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


class CuberGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("CuberBrain Trainer & Tester")
        self.root.geometry("420x380")
        self.root.resizable(False, False)

        self.brain = CuberBrain()
        self.total_epochs = 30000
        self.is_trained = False

        self.setup_ui()

    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(main_frame, text="CuberBrain (f(x) = x³)", font=("Segoe UI", 14, "bold")).pack(pady=(0, 15))

        self.round_var = tk.StringVar(value="Round: 0 / 30000")
        self.error_var = tk.StringVar(value="Error (MSE): --")

        ttk.Label(main_frame, textvariable=self.round_var, font=("Consolas", 11)).pack(anchor="w", pady=2)
        ttk.Label(main_frame, textvariable=self.error_var, font=("Consolas", 11)).pack(anchor="w", pady=2)

        self.progress = ttk.Progressbar(main_frame, orient="horizontal", length=380, mode="determinate", maximum=self.total_epochs)
        self.progress.pack(pady=15)

        self.train_btn = ttk.Button(main_frame, text="Start Training", command=self.start_training)
        self.train_btn.pack(pady=(0, 20))

        ttk.Separator(main_frame, orient="horizontal").pack(fill="x", pady=10)

        input_frame = ttk.Frame(main_frame)
        input_frame.pack(fill="x", pady=5)

        ttk.Label(input_frame, text="Enter a number:", font=("Segoe UI", 10)).pack(side="left", padx=(0, 10))
        self.num_entry = ttk.Entry(input_frame, width=12, state="disabled")
        self.num_entry.pack(side="left", padx=(0, 10))
        self.num_entry.bind("<Return>", lambda event: self.predict())

        self.predict_btn = ttk.Button(input_frame, text="Predict", command=self.predict, state="disabled")
        self.predict_btn.pack(side="left")

        self.pred_var = tk.StringVar(value="Predicted: --")
        self.actual_var = tk.StringVar(value="Actual: --")

        ttk.Label(main_frame, textvariable=self.pred_var, font=("Consolas", 11, "bold")).pack(anchor="w", pady=(15, 2))
        ttk.Label(main_frame, textvariable=self.actual_var, font=("Consolas", 11)).pack(anchor="w", pady=2)

    def start_training(self):
        self.train_btn.config(state="disabled")
        self.num_entry.config(state="disabled")
        self.predict_btn.config(state="disabled")
        threading.Thread(target=self.train_loop, daemon=True).start()

    def train_loop(self):
        raw_inputs = torch.linspace(-10, 10, 200).unsqueeze(1)
        raw_targets = raw_inputs ** 3
        inputs = raw_inputs / 10.0
        targets = raw_targets / 1000.0

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.brain.parameters(), lr=0.005)

        for epoch in range(self.total_epochs):
            guesses = self.brain(inputs)
            loss = criterion(guesses, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            current_round = epoch + 1
            if current_round % 50 == 0 or current_round == self.total_epochs:
                current_loss = loss.item()
                self.root.after(0, self.update_metrics, current_round, current_loss)

        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuber_brain.pth")
        torch.save(self.brain.state_dict(), model_path)
        self.root.after(0, self.on_training_complete)

    def update_metrics(self, current_round, current_loss):
        self.round_var.set(f"Round: {current_round} / {self.total_epochs}")
        self.error_var.set(f"Error (MSE): {current_loss:.8f}")
        self.progress["value"] = current_round

    def on_training_complete(self):
        self.is_trained = True
        self.train_btn.config(text="Training Complete", state="normal")
        self.num_entry.config(state="normal")
        self.predict_btn.config(state="normal")
        self.num_entry.focus()

    def predict(self):
        if not self.is_trained:
            return
        try:
            val = float(self.num_entry.get())
        except ValueError:
            self.pred_var.set("Predicted: Invalid number")
            self.actual_var.set("Actual: --")
            return

        with torch.no_grad():
            tensor_in = torch.tensor([[val / 10.0]], dtype=torch.float32)
            pred = (self.brain(tensor_in) * 1000.0).item()
            actual = val ** 3

        self.pred_var.set(f"Predicted: {pred:.4f}")
        self.actual_var.set(f"Actual:    {actual:.4f}")


if __name__ == "__main__":
    root = tk.Tk()
    app = CuberGUI(root)
    root.mainloop()