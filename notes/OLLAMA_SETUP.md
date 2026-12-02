# Installing Ollama and Picking a Model

Ollama lets you run large language models (LLMs) on your own computer. Every demo in this repo talks to a model running locally through Ollama.

---

## 1. Install Ollama

### Windows
1. Download the installer from **https://ollama.com/download/windows** and run `OllamaSetup.exe`.
   - Or, from PowerShell: `winget install Ollama.Ollama`
2. Ollama starts in the background on its own (you'll see the llama icon in the system tray).
3. Open a **new** PowerShell window and check it works:
   ```powershell
   ollama --version
   ```

### macOS
1. Download the app from **https://ollama.com/download/mac**, unzip it, and drag **Ollama** into **Applications**.
   - Or, with Homebrew: `brew install ollama` and then `ollama serve` to start it.
2. Open the Ollama app once so it starts running in the background.
3. Check it in Terminal:
   ```bash
   ollama --version
   ```

### Linux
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

> **Quick test (all platforms):** open http://localhost:11434 in a browser. You should see `Ollama is running`.

---

## 2. Choosing a model: bigger is better, *if your machine can handle it*

A model with more parameters (e.g. `9b` instead of `4b`) usually gives smarter, more accurate answers. But a bigger model also needs more of your hardware:

| Resource | Why it matters | Rule of thumb |
|----------|----------------|---------------|
| **RAM** | The whole model is loaded into memory. If it doesn't fit, it won't run or will be extremely slow. | Model download size + about 2–4 GB spare. A 16 GB machine is comfortable with models up to ~5 GB. |
| **GPU (VRAM)** | A dedicated GPU (NVIDIA / AMD, or Apple Silicon M-series) runs models **many times faster** than a CPU. | If the model fits in your GPU's VRAM, you can go bigger. No dedicated GPU means stay small. |
| **CPU** | Without a usable GPU, the CPU does all the work. More cores = faster answers. | On a laptop CPU, models of 4B parameters or less give usable speed. |

**Want the best performance?** Look up your own system specs first:

- **Windows:** Task Manager → *Performance* tab (shows CPU, Memory, GPU)
- **macOS:**  → *About This Mac* (shows chip and memory)
- **Linux:** `lscpu`, `free -h`, and `lspci | grep -i vga` (or `nvidia-smi` for NVIDIA cards)

Then try the largest model that fits comfortably in your RAM/VRAM, and step down if answers come back too slowly.

---

## 3. Recommended setup (if your machine is similar to the demo machine)

These demos were built and tested on this machine:

| Component | Spec |
|-----------|------|
| CPU | Intel Core i5-1235U (12th Gen, 10 cores / 12 threads) |
| RAM | 16 GB |
| GPU | Intel Iris Xe (integrated, no dedicated GPU) |

If your computer is **about the same or better**, these models will work well:

### Qwen 3.5 (4B): main chat / agent model used in the demos
Good at following instructions and calling tools, and small enough (~3.3 GB) to run on a laptop.

```bash
ollama pull qwen3.5:4b
ollama run qwen3.5:4b
```

### Llama 3.1 (CPU-only build): for machines without a usable GPU
A version of Llama 3.1 8B set up to run only on the CPU (~4.7 GB). Useful when the integrated GPU causes errors or slowdowns.

```bash
ollama pull steamdj/llama3.1-cpu-only
ollama run steamdj/llama3.1-cpu-only
```

Inside `ollama run`, type a message and press Enter. Type `/bye` to exit.

### Weaker or stronger machine?
- **Less than 16 GB RAM / older CPU:** try the smaller `qwen3.5:2b`
  ```bash
  ollama pull qwen3.5:2b
  ```
- **32 GB+ RAM or a dedicated GPU with 8 GB+ VRAM:** try the larger `qwen3.5:9b`
  ```bash
  ollama pull qwen3.5:9b
  ```

---

## 4. Handy commands

```bash
ollama list              # show models you have downloaded
ollama ps                # show models currently loaded in memory
ollama rm <model-name>   # delete a model to free disk space
```
