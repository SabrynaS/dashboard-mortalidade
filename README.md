# Mortalidade × condições socioeconômicas nos municípios brasileiros

Painel interativo do projeto CRISP-DM da disciplina Ciência de Dados (UFMA), Fase 6 (Implantação).
Autora: Sabryna Rodrigues Araújo.

Relaciona os óbitos de 2024 (SIM/DATASUS) aos indicadores socioeconômicos do IBGE e do Censo 2022, com os
resultados da modelagem (regressão binomial negativa, Random Forest e k-means).

## Páginas
- **Mapa da mortalidade**: mapa interativo dos municípios ou das UFs, com escolha do indicador e filtros por região e UF.
- **Causas de morte**: grupos de causas (CID-10) e pirâmide de óbitos por sexo e faixa etária, para o Brasil, uma região, uma UF ou um município.
- **Indicadores e modelo**: razões de taxas da regressão, relação entre cada indicador e a mortalidade, importância das variáveis.
- **Municípios prioritários**: perfis do k-means, mapa e lista para download.
- **Ficha do município**: indicadores do município comparados com a UF e o Brasil.
- **Sobre os dados**: fontes, método e limitações.

## Arquivos
| Arquivo | Origem |
|---|---|
| `app.py` | Código do painel (Streamlit) |
| `requirements.txt` | Bibliotecas |
| `.streamlit/config.toml` | Tema claro |
| `data/base_analitica_municipal.csv` | Base analítica (Fase 3) |
| `data/resultados_modelagem_municipal.csv` | Resultados por município (Fase 4) |
| `data/rr_mortalidade.csv`, `data/rr_homicidio.csv`, `data/importancia_rf.csv`, `data/avaliacao_modelos.csv` | Resultados dos modelos (Fase 4) |
| `data/causas_municipio.csv`, `data/sexo_faixa_municipio.csv` | Gerados pelo notebook `preparar_dados_dashboard.ipynb` |
| `data/malha_municipios.geojson`, `data/malha_ufs.geojson` | Malha municipal do IBGE (via projeto geodata-br), simplificada |

## Atualização
O painel não consulta o DATASUS a cada acesso. Para atualizar, rode os notebooks das Fases 2 a 4 e o
`preparar_dados_dashboard.ipynb` com o novo ano e substitua os arquivos da pasta `data`; o Streamlit Cloud
republica o painel automaticamente.

## Rodar localmente
```
pip install -r requirements.txt
streamlit run app.py
```
