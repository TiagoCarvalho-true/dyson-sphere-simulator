#!/usr/bin/env python3
"""
🌌 Esfera de Dyson — Simulação com Relatividade Geral

Simulação 3D interativa de uma Esfera de Dyson com efeitos de
Relatividade Geral: curvatura do espaço-tempo, geodésicas,
dilatação temporal, lensing gravitacional, e dinâmica N-body.

Stack: Open3D + EinsteinPy + REBOUND + NumPy + Astropy

CONTROLES:
  [M] — Alternar Schwarzschild ↔ Kerr
  [G] — Toggle grade de espaço-tempo
  [L] — Toggle lensing gravitacional
  [H] — Toggle horizonte de eventos
  [T] — Toggle geodésica
  [R] — Toggle cores de redshift
  [+/-] — Aumentar/diminuir intensidade do warp
  [Q/ESC] — Sair

Autor: Projeto Esfera de Dyson
"""

import sys
import os

# Força UTF-8 no Windows (evita UnicodeEncodeError com cp1252)
os.environ["PYTHONUTF8"] = "1"
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Adiciona o diretório raiz ao path para imports relativos
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from physics.constants import SimConfig
from visualization.renderer import DysonSimRenderer


def main():
    """Ponto de entrada principal da simulação."""
    
    # ══════════════════════════════════════════════════════════
    # CONFIGURAÇÃO — AJUSTE AQUI!
    # ══════════════════════════════════════════════════════════
    
    config = SimConfig(
        # ── Estrela Central ──
        mass=2.0,                       # Massa em unidades geométricas
        metric="Schwarzschild",         # Começa com Schwarzschild (use [M] para alternar)
        spin=0.0,                       # Spin de Kerr (0-0.999)
        star_radius=1.0,                # Raio visual da estrela
        
        # ── Enxame de Satélites ──
        num_satellites=3000,            # Total de satélites visuais
        shell_radius=10.0,             # Raio da esfera de Dyson
        shell_jitter=0.3,              # Variação aleatória no raio
        
        # ── Dinâmica N-body (REBOUND) ──
        use_nbody=True,                # Usar REBOUND para órbitas reais
        nbody_dt=0.01,                 # Timestep do integrador
        nbody_satellites=500,          # Satélites simulados (↓ para performance)
        
        # ── Geodésica Demo ──
        geodesic_start_r=40.0,         # Distância inicial
        geodesic_start_theta=1.5708,   # π/2 (plano equatorial)
        geodesic_start_phi=0.0,
        geodesic_momentum_r=0.0,       # Momento radial
        geodesic_momentum_theta=0.0,
        geodesic_momentum_phi=3.83,    # Momento angular
        geodesic_steps=800,            # Passos da integração
        geodesic_delta=0.5,            # Tamanho do passo
        
        # ── Grade de Espaço-tempo ──
        show_spacetime_grid=True,
        grid_size=30.0,                # Extensão da grade
        grid_resolution=25,            # Linhas por eixo
        warp_strength=8.0,             # Intensidade visual do warp (use [+/-])
        
        # ── Efeitos Visuais ──
        show_geodesic=True,
        show_event_horizon=True,
        show_lensing=True,
        show_redshift_colors=True,
        
        # ── Animação ──
        rotation_speed=0.003,
        animation_dt=0.02,
        
        # ── Janela ──
        window_width=1280,
        window_height=960,
        window_title="🌌 Esfera de Dyson — Simulação com Relatividade Geral",
        
        # ── Material ──
        material="graphene",
    )
    
    # ══════════════════════════════════════════════════════════
    # EXECUÇÃO
    # ══════════════════════════════════════════════════════════
    
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     🌌 ESFERA DE DYSON — RELATIVIDADE GERAL 3D        ║")
    print("║                                                        ║")
    print("║   Open3D + EinsteinPy + REBOUND + NumPy                ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    
    # Verifica dependências
    _check_dependencies()
    
    # Cria e executa o renderer
    renderer = DysonSimRenderer(config)
    renderer.run()


def _check_dependencies():
    """Verifica se todas as dependências estão instaladas."""
    deps = {
        'open3d': 'open3d',
        'numpy': 'numpy',
        'scipy': 'scipy',
    }
    
    optional_deps = {
        'einsteinpy': 'einsteinpy (geodésicas GR)',
        'rebound': 'rebound (N-body)',
        'astropy': 'astropy (constantes)',
    }
    
    # Obrigatórias
    missing = []
    for module, name in deps.items():
        try:
            __import__(module)
            print(f"  ✅ {name}")
        except ImportError:
            missing.append(name)
            print(f"  ❌ {name} — NÃO ENCONTRADO")
    
    if missing:
        print(f"\n  ⛔ Dependências obrigatórias faltando: {', '.join(missing)}")
        print(f"  Execute: pip install {' '.join(missing)}")
        sys.exit(1)
    
    # Opcionais
    print()
    for module, desc in optional_deps.items():
        try:
            __import__(module)
            print(f"  ✅ {desc}")
        except ImportError:
            print(f"  ⚠️  {desc} — não encontrado (usando fallback)")
    
    print()


if __name__ == "__main__":
    main()
