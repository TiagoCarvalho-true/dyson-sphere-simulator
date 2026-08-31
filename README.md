# 🌌 Esfera de Dyson — Simulação com Relatividade Geral

Simulação 3D interativa de uma Esfera de Dyson com efeitos de Relatividade Geral.

## Stack
- **Open3D** — Visualização 3D
- **EinsteinPy** — Geodésicas e métricas GR
- **REBOUND** — Dinâmica N-body do enxame
- **NumPy/SciPy** — Cálculos numéricos
- **Astropy** — Constantes físicas

## Execução

```bash
uv sync
uv run python main.py
```

## Controles

| Tecla | Ação |
|:------|:-----|
| **M** | Alternar Schwarzschild ↔ Kerr |
| **G** | Toggle grade de espaço-tempo |
| **L** | Toggle lensing gravitacional |
| **H** | Toggle horizonte de eventos |
| **T** | Toggle geodésica |
| **R** | Toggle cores de redshift |
| **+/-** | Intensidade do warp |
| **Q/ESC** | Sair |
