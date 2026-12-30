# MiniGrid Navigation with Imagined Transitions of a World Model

**This is a minigrid navigation task using deep reinforcement learning (DRL) with imagined transitions of a world model, hence the name "imagera". 
Deterministic transitions of the world model are augmented using structured state-space sequence (S4) and selective variants (S6) models as in Mamba.
Visual demonstrations of the minigrid navigation task are available at [...](https://youtu.be/Bguwxrdpm9Y).**

---

## Table of Contents

* [Prerequisites](#prerequisites)
* [Dependencies](#dependencies)
* [Results](#results)
* [Citation](#citation)
* [Contributing](#contributing)
* [License](#license)
* [Acknowledgments](#acknowledgments)

---

## Prerequisites

* Windows 11 (recommended) with WSL2 installed
* Ubuntu 24.04 LTS running under WSL2
* NVIDIA GPU
* Latest NVIDIA Windows driver with WSL support

---

### 1. Verify Ubuntu Version

```bash
lsb_release -a
```

Expected output:

```text
Distributor ID: Ubuntu
Description:    Ubuntu 24.04.x LTS
Release:        24.04
Codename:       noble
```

---

### 2. Verify GPU Access

Verify that WSL can access the GPU:

```bash
nvidia-smi
```

If successful, your GPU information should be displayed.

> If `nvidia-smi` does not work, install or update the Windows NVIDIA driver before continuing.

---

### 3. Install the Official CUDA Toolkit

Update packages:

```bash
sudo apt update
sudo apt install -y wget
```

Download the NVIDIA CUDA repository keyring:

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
```

Install it:

```bash
sudo dpkg -i cuda-keyring_1.1-1_all.deb
```

Refresh package lists:

```bash
sudo apt update
```

Install the CUDA Toolkit:

```bash
sudo apt install -y cuda-toolkit
```

---

### 4. Verify CUDA Installation

Verify that the CUDA compiler exists:

```bash
ls /usr/local/cuda/bin/nvcc
```

Expected:

```text
/usr/local/cuda/bin/nvcc
```

---

### 5. Add CUDA to Your PATH

Append CUDA to your shell configuration:

```bash
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
```

Reload your shell:

```bash
source ~/.bashrc
```

---

### 6. Verify CUDA

```bash
nvcc --version
```

```bash
which nvcc
```

```bash
nvidia-smi
```

---

### 7. Prevent JAX GPU Memory Preallocation (Recommended)

JAX attempts to reserve most of the GPU memory by default. On consumer GPUs and WSL2 this may produce `CUDA_ERROR_OUT_OF_MEMORY` warnings.

To disable GPU preallocation permanently:

```bash
echo 'export XLA_PYTHON_CLIENT_PREALLOCATE=false' >> ~/.bashrc
echo 'export XLA_PYTHON_CLIENT_ALLOCATOR=platform' >> ~/.bashrc
source ~/.bashrc
```

Or launch the application with (platform optional):

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_PYTHON_CLIENT_ALLOCATOR=platform \
uv run -m minigrid_imagera.wm.main
```

---

### 8. Create the Project

Create the project directory:

```bash
mkdir minigrid_imagera
cd minigrid_imagera
```

Initialize Git and rename the default branch:

```bash
git init
git branch -M main
```

Initialize the Python project:

```bash
uv init
```

Create the virtual environment:

```bash
uv venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
uv add minigrid
uv add "jax[cuda13]"
uv add flax
uv add matplotlib
```

Verify an installed package:

```bash
uv pip show gymnasium
```

Synchronize and lock dependencies:

```bash
uv sync
uv lock
```

Stage the project files for the initial commit:

```bash
git add .
```

(Optional)

```bash
git commit -m "Initial project setup"
```

Connect the local repository to GitHub:

```bash
git remote add origin https://github.com/tudor-andrei/minigrid_imagera.git
```

Push the main branch:

```bash
git push -u origin main
```

Future commits can be pushed with:

```bash
git push
```

---

### 9. Verify the Python Environment

```bash
uv pip show flax
uv pip show jax
```

or

```bash
uv run python -c "import flax, jax; print(flax.__version__); print(jax.__version__)"
```

---

### 10. Run the Project

```bash
uv run -m minigrid_imagera.wm.main
```

---

### Troubleshooting

#### `nvcc` not found

Verify that it exists:

```bash
ls /usr/local/cuda/bin/nvcc
```

If the file exists, reload your shell:

```bash
source ~/.bashrc
```

or simply open a new terminal.

---

#### CUDA Out of Memory

Launch with:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_PYTHON_CLIENT_ALLOCATOR=platform \
uv run -m minigrid_imagera.wm.main
```

---

#### Flax Optimizer API

For Flax 0.11+:

```python
optimizer.update(model, grads)
```

instead of:

```python
optimizer.update(grads)
```

---

#### Project Structure

```
minigrid_imagera/
├── .venv/
├── .gitignore
├── .python-version
├── minigrid_imagera/
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
├── README.md
├── uv.lock
└── 
```

---

### Notes

* Use the **official NVIDIA CUDA Toolkit** rather than Ubuntu's `nvidia-cuda-toolkit` package.
* Do **not** install Linux NVIDIA drivers inside WSL.
* WSL2 automatically uses the Windows NVIDIA driver.
* Verify GPU access at any time with:

```bash
nvidia-smi
```

---

## Dependencies

| Package      | Version                               |
| :----------- | :------------------------------------ |
| Python       | 3.12+                                 |
| CUDA Toolkit | 13.x                                  |
| JAX          | 0.10.2                                |
| Flax         | 0.12.7                                |
| MiniGrid     | 3.1.0                                 |
| Matplotlib   | 3.11.0                                |

Verify installed versions:

```bash
uv pip show jax
uv pip show flax
uv pip show gymnasium
```

or

```bash
uv run python -c "import jax, flax, gymnasium; print(f'JAX: {jax.__version__}'); print(f'Flax: {flax.__version__}'); print(f'Gymnasium: {gymnasium.__version__}')"
```

---

## Results

This section will contain training results and visualizations as the project evolves, including:

* Training loss curves
* Reconstruction quality
* World model predictions
* Latent state visualizations
* Evaluation videos and demonstrations.

---

## Citation

If you use this repository in your research, please cite:

```bibtex
@software{paleu2026_minigrid_imagera,
  author = {Tudor-Andrei Paleu},
  title = {MiniGrid Imagera},
  year = {2026},
  url = {https://github.com/tudor-andrei/minigrid_imagera.git}
}
```

---

## Contributing

Contributions are welcome. Please follow the guidelines in [CONTRIBUTING.md](CONTRIBUTING.md) (to be added). If you would like to contribute:

1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Open a pull request.

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgments

* The DreamerV2 and DreamerV3 papers for the world model architecture.
* The Mamba paper for inspiration on state-space sequence modeling.
* The Farama Foundation for developing and maintaining MiniGrid.
* The JAX, Flax, Optax, and XLA teams for providing an excellent machine learning ecosystem.
* NVIDIA for CUDA and GPU acceleration support under WSL2.
