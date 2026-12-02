# 🦙 Installing Ollama and Picking a Model

Ollama lets you run large language models (LLMs) on your own computer. Every demo in this repo talks to a model running locally through Ollama.

> [!IMPORTANT]
> **Before you start any demo, you need two things:**
> 1. ✅ **Ollama installed and running** (Section 1)
> 2. ✅ **At least one model pulled** (Section 3). For most people that's **`qwen3.5:4b`**.

---

## 1️⃣ Install Ollama

### 🪟 Windows
1. Download the installer from **https://ollama.com/download/windows** and run `OllamaSetup.exe`.
   - Or, from PowerShell: `winget install Ollama.Ollama`
2. Ollama starts in the background on its own (you'll see the llama icon in the system tray).
3. Open a **new** PowerShell window and check it works:
   ```powershell
   ollama --version
   ```

> [!WARNING]
> **Windows: open a NEW terminal after installing.** A terminal that was already open won't see the `ollama` command, and you'll get *"ollama is not recognized"*.

### 🍎 macOS
1. Download the app from **https://ollama.com/download/mac**, unzip it, and drag **Ollama** into **Applications**.
   - Or, with Homebrew: `brew install ollama` and then `ollama serve` to start it.
2. Open the Ollama app once so it starts running in the background.
3. Check it in Terminal:
   ```bash
   ollama --version
   ```

### 🐧 Linux
1. Run the official install script:
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ```
2. The script sets Ollama up as a background service. If it isn't running, start it with:
   ```bash
   sudo systemctl start ollama
   ```
3. Check it:
   ```bash
   ollama --version
   ```

> [!TIP]
> **✅ Quick test (all platforms):** open **http://localhost:11434** in a browser.
> You should see **`Ollama is running`**. If you don't, the demos **will not work**. Go back and start Ollama.

---

## 2️⃣ Choosing a model: bigger is better, *if your machine can handle it*

> [!IMPORTANT]
> **A bigger model is ALWAYS smarter, but ONLY if your machine can handle it.**
> A model with more parameters (e.g. `9b` instead of `4b`) gives better answers, but it needs more **RAM**, **CPU** and **GPU**.
> A model that's too big for your machine will be **painfully slow or won't run at all**.

| Resource | Why it matters | Rule of thumb |
|----------|----------------|---------------|
| 🧠 **RAM** | The whole model is loaded into memory. If it doesn't fit, it won't run or will be extremely slow. | **Model size + 2–4 GB spare.** A 16 GB machine is comfortable with models up to ~5 GB. |
| 🎮 **GPU (VRAM)** | A dedicated GPU (NVIDIA / AMD, or Apple Silicon M-series) runs models **many times faster** than a CPU. | **Fits in VRAM? Go bigger.** No dedicated GPU means stay small. |
| ⚙️ **CPU** | Without a usable GPU, the CPU does all the work. More cores = faster answers. | **Laptop CPU only? Stick to ≤ 4B models.** |

> [!TIP]
> **Want MAXIMUM performance? Look up your own system specs first:**
> - **Windows:** Task Manager → *Performance* tab (shows CPU, Memory, GPU)
> - **macOS:**  → *About This Mac* (shows chip and memory)
> - **Linux:** `lscpu`, `free -h`, and `lspci | grep -i vga` (or `nvidia-smi` for NVIDIA cards)
>
> Then **try the largest model that fits comfortably** in your RAM/VRAM, and **step down** if answers come back too slowly.

---

## 3️⃣ Recommended setup (if your machine is similar to the demo machine)

These demos were built and tested on this machine:

| Component | Spec |
|-----------|------|
| **CPU** | Intel Core i5-1235U (12th Gen, 10 cores / 12 threads) |
| **RAM** | **16 GB** |
| **GPU** | Intel Iris Xe (**integrated, no dedicated GPU**) |

> [!IMPORTANT]
> **If your computer is about the same or better, use these models.** 👇

### ⭐ Qwen 3.5 (4B): main chat / agent model used in the demos
Good at following instructions and calling tools, and small enough (**~3.3 GB**) to run on a laptop.

```bash
ollama pull qwen3.5:4b
ollama run qwen3.5:4b
```

### 🖥️ Llama 3.1 (CPU-only build): for machines without a usable GPU
A version of Llama 3.1 8B set up to run only on the CPU (**~4.7 GB**). Useful when the integrated GPU causes errors or slowdowns.

```bash
ollama pull steamdj/llama3.1-cpu-only
ollama run steamdj/llama3.1-cpu-only
```

> [!NOTE]
> Inside `ollama run`, type a message and press **Enter**. Type **`/bye`** to exit.

### ⚖️ Weaker or stronger machine?

| Your machine | Use this model | Command |
|--------------|----------------|---------|
| 🔻 **Less than 16 GB RAM / older CPU** | `qwen3.5:2b` (smaller) | `ollama pull qwen3.5:2b` |
| ✅ **About the same as above** | `qwen3.5:4b` (default) | `ollama pull qwen3.5:4b` |
| 🔺 **32 GB+ RAM or a GPU with 8 GB+ VRAM** | `qwen3.5:9b` (larger) | `ollama pull qwen3.5:9b` |

> [!WARNING]
> **Don't pull a model bigger than your RAM can hold.** If your whole computer freezes or slows to a crawl, the model is too big. Run `ollama rm <model-name>` and pick a smaller one.

---

## 4️⃣ Handy commands

```bash
ollama list              # show models you have downloaded
ollama ps                # show models currently loaded in memory
ollama rm <model-name>   # delete a model to free disk space
```
