"""
Cálculo de tensão de casca para a Esfera de Dyson.

Usa a equação de Laplace-Young generalizada para membranas esféricas
sob pressão de radiação e gravidade.

σ = (P_rad - P_grav) × R / (2 × t)

Onde:
  σ = tensão de membrana (Pa)
  P_rad = pressão de radiação (N/m²)
  P_grav = "pressão" gravitacional efetiva (peso por área)
  R = raio da esfera
  t = espessura da casca
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

from physics.constants import (
    GRAV_CONST,
    LIGHT_SPEED,
    SOLAR_LUMINOSITY,
    AU_METERS,
    MATERIALS,
    Material,
    solar_mass_to_kg,
    eddington_luminosity,
)


@dataclass
class ShellStressResult:
    """Resultado da análise de tensão da casca."""
    membrane_stress: float        # Pa — tensão de membrana
    radiation_pressure: float     # Pa — pressão de radiação na superfície
    gravitational_pressure: float # Pa — "pressão" gravitacional
    net_pressure: float           # Pa — pressão líquida (rad - grav)
    safety_factor: float          # Adimensional — σ_yield / σ_membrana
    shell_mass: float             # kg — massa total da casca
    is_stable: bool               # Se a casca suporta (safety > 1)
    failure_mode: str             # Descrição do modo de falha
    material_name: str            # Nome do material usado


class ShellStressAnalyzer:
    """Analisa a viabilidade estrutural da casca da Esfera de Dyson.
    
    Calcula se a esfera aguenta a pressão de radiação da estrela
    sem se romper, considerando a gravidade que a mantém em posição.
    """
    
    def __init__(
        self,
        star_mass_solar: float = 1.0,
        star_luminosity_solar: float = 1.0,
        shell_radius_au: float = 1.0,
        shell_thickness_m: float = 1.0,
        material_key: str = "graphene",
    ):
        """
        Args:
            star_mass_solar: Massa da estrela em massas solares.
            star_luminosity_solar: Luminosidade em luminosidades solares.
            shell_radius_au: Raio da esfera em UA.
            shell_thickness_m: Espessura da casca em metros.
            material_key: Chave do material no catálogo MATERIALS.
        """
        self.star_mass_kg = solar_mass_to_kg(star_mass_solar)
        self.luminosity = star_luminosity_solar * SOLAR_LUMINOSITY
        self.radius = shell_radius_au * AU_METERS
        self.thickness = shell_thickness_m
        self.material = MATERIALS.get(material_key, MATERIALS["graphene"])
    
    def analyze(self) -> ShellStressResult:
        """Executa análise completa de tensão.
        
        Returns:
            ShellStressResult com todos os dados da análise.
        """
        # ── Pressão de Radiação ──
        # P_rad = L / (4π R² c)
        # É a pressão exercida pela luz da estrela na casca
        P_rad = self.luminosity / (4.0 * np.pi * self.radius ** 2 * LIGHT_SPEED)
        
        # ── "Pressão" Gravitacional ──
        # Peso da casca por unidade de área
        # Massa da casca = 4π R² × t × ρ
        # Força gravitacional total = G M m_shell / R²
        # Pressão gravitacional = F_grav / (4π R²)
        shell_mass = 4.0 * np.pi * self.radius ** 2 * self.thickness * self.material.density
        F_grav = GRAV_CONST * self.star_mass_kg * shell_mass / self.radius ** 2
        P_grav = F_grav / (4.0 * np.pi * self.radius ** 2)
        
        # ── Pressão Líquida ──
        # Se P_rad > P_grav: a esfera quer expandir (tensão na casca)
        # Se P_rad < P_grav: a esfera quer colapsar (compressão)
        P_net = P_rad - P_grav
        
        # ── Tensão de Membrana (Laplace-Young) ──
        # σ = |P_net| × R / (2 × t)
        sigma = abs(P_net) * self.radius / (2.0 * self.thickness)
        
        # ── Fator de Segurança ──
        safety = self.material.yield_strength / sigma if sigma > 0 else np.inf
        
        # ── Modo de Falha ──
        if safety >= 2.0:
            failure_mode = "ESTÁVEL — Margem de segurança adequada"
        elif safety >= 1.0:
            failure_mode = "MARGINAL — Próximo ao limite de ruptura"
        elif P_net > 0:
            failure_mode = "RUPTURA POR EXPANSÃO — Pressão de radiação excede capacidade"
        else:
            failure_mode = "COLAPSO GRAVITACIONAL — Gravidade excede sustentação"
        
        return ShellStressResult(
            membrane_stress=sigma,
            radiation_pressure=P_rad,
            gravitational_pressure=P_grav,
            net_pressure=P_net,
            safety_factor=safety,
            shell_mass=shell_mass,
            is_stable=safety >= 1.0,
            failure_mode=failure_mode,
            material_name=self.material.name,
        )
    
    def compare_materials(self) -> dict:
        """Compara todos os materiais do catálogo para a configuração atual.
        
        Returns:
            Dict[str, ShellStressResult] — resultado por material.
        """
        results = {}
        original_material = self.material
        
        for key, mat in MATERIALS.items():
            self.material = mat
            results[key] = self.analyze()
        
        self.material = original_material
        return results
    
    def find_minimum_thickness(self, safety_target: float = 2.0) -> float:
        """Encontra a espessura mínima para atingir o fator de segurança desejado.
        
        Resolve: σ_yield / σ = safety_target
        → t = |P_net| × R / (2 × σ_yield / safety_target)
        
        Returns:
            Espessura mínima em metros.
        """
        # Pressão de radiação (não depende da espessura)
        P_rad = self.luminosity / (4.0 * np.pi * self.radius ** 2 * LIGHT_SPEED)
        
        # Para simplificar, assumimos P_grav << P_rad (tipicamente verdade para Dyson)
        # Caso contrário, seria necessário resolver equação cúbica
        P_net_approx = P_rad  # Aproximação conservadora
        
        t_min = P_net_approx * self.radius * safety_target / (2.0 * self.material.yield_strength)
        
        return t_min
