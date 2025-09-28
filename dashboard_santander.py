import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import networkx as nx
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Importar sistema RAG
from rag_system import create_chat_interface

# Importar visualizações avançadas
from visualizacoes_avancadas import (
    create_sankey_diagram,
    create_network_graph,
    create_heatmap_temporal,
    create_risk_score_chart,
    create_sector_analysis,
    create_saldo_progress_chart
)

# Configuração da página
st.set_page_config(
    page_title="Dashboard Santander - Análise de CNPJs",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
<style>
    .main-header {
        font-size: 1.8rem;
        color: #e60012;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 0.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #e60012;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
    .stMetric {
        font-size: 8px;
    }
    .stMetric [data-testid="metric-container"] {
        font-size: 8px;
    }
    .stMetric [data-testid="metric-value"] {
        font-size: 10px;
    }
    .stMetric [data-testid="metric-label"] {
        font-size: 6px;
    }
    .stMetric [data-testid="metric-delta"] {
        font-size: 6px;
    }
    /* CSS mais específico para métricas principais */
    div[data-testid="metric-container"] {
        font-size: 8px !important;
    }
    div[data-testid="metric-container"] > div {
        font-size: 8px !important;
    }
    div[data-testid="metric-container"] [data-testid="metric-value"] {
        font-size: 10px !important;
    }
    div[data-testid="metric-container"] [data-testid="metric-label"] {
        font-size: 6px !important;
    }
    div[data-testid="metric-container"] [data-testid="metric-delta"] {
        font-size: 6px !important;
    }
    .stDataFrame {
        font-size: 8px;
    }
    .stSelectbox {
        font-size: 9px;
    }
    .stSubheader {
        font-size: 12px;
    }
    .stMarkdown h3 {
        font-size: 11px;
    }
    .stMarkdown h4 {
        font-size: 10px;
    }
    .stMarkdown h2 {
        font-size: 13px;
    }
    .stMarkdown h1 {
        font-size: 40px;
    }
    .stExpander {
        font-size: 9px;
    }
</style>
""", unsafe_allow_html=True)

def format_currency(value):
    """Formatar valores monetários com ponto como separador de milhares"""
    if pd.isna(value) or value == 0:
        return "R$ 0"
    return f"R$ {value:,.0f}".replace(",", ".")

def load_data():
    """Carregar dados dos arquivos CSV"""
    try:
        # Carregar dados de informações (usar separador ponto e vírgula)
        df_infos = pd.read_csv('dados/Base_Infos.csv', sep=';')
        
        # Carregar dados de transações (usar separador ponto e vírgula)
        df_transacoes = pd.read_csv('dados/Base_Transacoes.csv', sep=';')
        
        # Converter datas
        df_infos['DT_REFE'] = pd.to_datetime(df_infos['DT_REFE'])
        df_transacoes['DT_REFE'] = pd.to_datetime(df_transacoes['DT_REFE'])
        
        return df_infos, df_transacoes
    except Exception as e:
        st.error(f"Erro ao carregar dados: {e}")
        return None, None

def calcular_momento_vida(df_infos, cnpj_selecionado):
    """Calcular momento de vida da empresa"""
    dados_cnpj = df_infos[df_infos['ID'] == cnpj_selecionado].copy()
    
    if len(dados_cnpj) == 0:
        return "N/A", 0
    
    # Calcular idade em meses
    idade_meses = len(dados_cnpj)
    
    # Calcular crescimento do saldo
    saldo_inicial = dados_cnpj['VL_SLDO'].iloc[0]
    saldo_final = dados_cnpj['VL_SLDO'].iloc[-1]
    crescimento_saldo = ((saldo_final - saldo_inicial) / abs(saldo_inicial)) * 100 if saldo_inicial != 0 else 0
    
    # Calcular estabilidade (coeficiente de variação)
    cv_saldo = dados_cnpj['VL_SLDO'].std() / dados_cnpj['VL_SLDO'].mean() if dados_cnpj['VL_SLDO'].mean() != 0 else 1
    
    # Classificar momento de vida
    if idade_meses <= 2:
        momento = "Iniciante"
        score = 20
    elif crescimento_saldo > 20 and cv_saldo < 0.3:
        momento = "Desenvolvimento"
        score = 80
    elif crescimento_saldo > 0 and cv_saldo < 0.5:
        momento = "Madura"
        score = 60
    elif crescimento_saldo < -10:
        momento = "Declínio"
        score = 20
    else:
        momento = "Madura"
        score = 50
    
    return momento, score

def calcular_saude_empresa(df_infos, df_transacoes, cnpj_selecionado):
    """Calcular saúde da empresa (0-100)"""
    dados_cnpj = df_infos[df_infos['ID'] == cnpj_selecionado].copy()
    
    if len(dados_cnpj) == 0:
        return 0, "N/A"
    
    # Fatores de saúde
    saldo_atual = dados_cnpj['VL_SLDO'].iloc[-1]
    saldo_inicial = dados_cnpj['VL_SLDO'].iloc[0]
    
    # 1. Crescimento do saldo (30%)
    crescimento = ((saldo_atual - saldo_inicial) / abs(saldo_inicial)) * 100 if saldo_inicial != 0 else 0
    score_crescimento = min(100, max(0, 50 + crescimento * 2))
    
    # 2. Estabilidade (25%)
    cv_saldo = dados_cnpj['VL_SLDO'].std() / dados_cnpj['VL_SLDO'].mean() if dados_cnpj['VL_SLDO'].mean() != 0 else 1
    score_estabilidade = min(100, max(0, 100 - (cv_saldo * 100)))
    
    # 3. Posição do saldo (25%)
    faturamento = dados_cnpj['VL_FATU'].iloc[0]
    ratio_saldo_fatu = (saldo_atual / faturamento) * 100 if faturamento != 0 else 0
    score_posicao = min(100, max(0, ratio_saldo_fatu * 0.5))  # Reduzido de *2 para *0.5
    
    # 4. Tendência mensal (20%)
    if len(dados_cnpj) > 1:
        deltas = dados_cnpj['VL_SLDO'].diff().dropna()
        meses_positivos = len(deltas[deltas > 0])
        score_tendencia = (meses_positivos / len(deltas)) * 100
    else:
        score_tendencia = 50
    
    # Score final ponderado (garantir que não passe de 100)
    score_final = min(100, max(0, score_crescimento * 0.3 + score_estabilidade * 0.25 + 
                   score_posicao * 0.25 + score_tendencia * 0.2))
    
    # Categorizar saúde
    if score_final >= 80:
        categoria = "Alta"
    elif score_final >= 60:
        categoria = "Média"
    else:
        categoria = "Baixa"
    
    return score_final, categoria

def calcular_risco_dependencia(df_transacoes, cnpj_selecionado):
    """Calcular risco de dependência (0-100)"""
    # Transações do CNPJ
    transacoes_cnpj = df_transacoes[
        (df_transacoes['ID_PGTO'] == cnpj_selecionado) | 
        (df_transacoes['ID_RCBE'] == cnpj_selecionado)
    ].copy()
    
    if len(transacoes_cnpj) == 0:
        return 0, "N/A"
    
    # Calcular HHI para concentração
    def calculate_hhi(values):
        if len(values) == 0:
            return 0
        total = sum(values)
        if total == 0:
            return 0
        return sum((v/total)**2 for v in values)
    
    pagamentos = transacoes_cnpj[transacoes_cnpj['ID_PGTO'] == cnpj_selecionado]
    recebimentos = transacoes_cnpj[transacoes_cnpj['ID_RCBE'] == cnpj_selecionado]
    
    hhi_pagamento = calculate_hhi(pagamentos.groupby('ID_RCBE')['VL'].sum().values)
    hhi_recebimento = calculate_hhi(recebimentos.groupby('ID_PGTO')['VL'].sum().values)
    hhi_medio = (hhi_pagamento + hhi_recebimento) / 2
    
    # Calcular número de parceiros
    num_parceiros = len(set(pagamentos['ID_RCBE'].unique()) | set(recebimentos['ID_PGTO'].unique()))
    
    # Calcular volume total
    volume_total = pagamentos['VL'].sum() + recebimentos['VL'].sum()
    
    # Score de risco (0-100, onde 100 = alto risco)
    score_hhi = hhi_medio * 100  # HHI já está entre 0-1
    score_parceiros = min(100, max(0, 100 - (num_parceiros * 3)))  # Ajustado de *5 para *3
    score_volume = min(100, max(0, 100 - (volume_total / 100000)))  # Invertido: volume alto = risco baixo
    
    # Score final (média ponderada) - garantir que não passe de 100
    score_final = min(100, max(0, score_hhi * 0.5 + score_parceiros * 0.3 + score_volume * 0.2))
    
    # Categorizar risco
    if score_final >= 70:
        categoria = "Alto"
    elif score_final >= 40:
        categoria = "Médio"
    else:
        categoria = "Baixo"
    
    return score_final, categoria

def calcular_score_santander(df_infos, df_transacoes, cnpj_selecionado):
    """Calcular Score de Cliente Santander (SCS)"""
    
    def calculate_hhi(values):
        """Calcular Herfindahl-Hirschman Index"""
        if len(values) == 0:
            return 0
        total = sum(values)
        if total == 0:
            return 0
        return sum((v/total)**2 for v in values)
    
    # Dados do CNPJ selecionado
    dados_cnpj = df_infos[df_infos['ID'] == cnpj_selecionado].copy()
    
    if len(dados_cnpj) == 0:
        return 0, {}
    
    # Calcular idade da empresa (assumindo que começou em janeiro)
    idade_meses = len(dados_cnpj)
    
    # Calcular indicadores de liquidez
    saldo_atual = dados_cnpj['VL_SLDO'].iloc[-1]
    saldo_inicial = dados_cnpj['VL_SLDO'].iloc[0]
    variacao_saldo = saldo_atual - saldo_inicial
    
    # Burn rate (variação média mensal negativa)
    deltas = dados_cnpj['VL_SLDO'].diff().dropna()
    burn_rate = abs(deltas[deltas < 0].mean()) if len(deltas[deltas < 0]) > 0 else 0
    
    # Runway
    runway = saldo_atual / burn_rate if burn_rate > 0 else float('inf')
    
    # Análise de relacionamentos
    pagamentos = df_transacoes[df_transacoes['ID_PGTO'] == cnpj_selecionado]
    recebimentos = df_transacoes[df_transacoes['ID_RCBE'] == cnpj_selecionado]
    
    # HHI para concentração
    hhi_pagamento = calculate_hhi(pagamentos.groupby('ID_RCBE')['VL'].sum().values)
    hhi_recebimento = calculate_hhi(recebimentos.groupby('ID_PGTO')['VL'].sum().values)
    hhi_medio = (hhi_pagamento + hhi_recebimento) / 2
    
    # Diversificação
    num_relacionamentos = len(set(pagamentos['ID_RCBE'].unique()) | set(recebimentos['ID_PGTO'].unique()))
    
    # Volume de transações
    volume_total = pagamentos['VL'].sum() + recebimentos['VL'].sum()
    
    # Estabilidade (coeficiente de variação do saldo)
    cv_saldo = dados_cnpj['VL_SLDO'].std() / dados_cnpj['VL_SLDO'].mean() if dados_cnpj['VL_SLDO'].mean() != 0 else 1
    
    # Calcular scores por dimensão (0-20 cada)
    
    # 1. Liquidez (20 pontos)
    if saldo_atual > 0 and runway > 12:
        score_liquidez = 20
    elif saldo_atual > 0 and runway > 6:
        score_liquidez = 15
    elif saldo_atual > 0 and runway > 3:
        score_liquidez = 10
    elif saldo_atual > 0:
        score_liquidez = 5
    else:
        score_liquidez = 0
    
    # 2. Relacionamentos (20 pontos)
    if num_relacionamentos > 20 and hhi_medio < 0.3:
        score_relacionamentos = 20
    elif num_relacionamentos > 15 and hhi_medio < 0.5:
        score_relacionamentos = 15
    elif num_relacionamentos > 10 and hhi_medio < 0.7:
        score_relacionamentos = 10
    elif num_relacionamentos > 5:
        score_relacionamentos = 5
    else:
        score_relacionamentos = 0
    
    # 3. Tendências (20 pontos)
    if variacao_saldo > 0 and cv_saldo < 0.2:
        score_tendencias = 20
    elif variacao_saldo > 0 and cv_saldo < 0.4:
        score_tendencias = 15
    elif variacao_saldo > 0:
        score_tendencias = 10
    elif variacao_saldo > -saldo_atual * 0.1:
        score_tendencias = 5
    else:
        score_tendencias = 0
    
    # 4. Atividade (20 pontos)
    if volume_total > 1000000 and idade_meses >= 4:
        score_atividade = 20
    elif volume_total > 500000 and idade_meses >= 3:
        score_atividade = 15
    elif volume_total > 100000 and idade_meses >= 2:
        score_atividade = 10
    elif volume_total > 0:
        score_atividade = 5
    else:
        score_atividade = 0
    
    # 5. Risco (20 pontos)
    if saldo_atual > 0 and burn_rate < saldo_atual * 0.1 and cv_saldo < 0.3:
        score_risco = 20
    elif saldo_atual > 0 and burn_rate < saldo_atual * 0.2 and cv_saldo < 0.5:
        score_risco = 15
    elif saldo_atual > 0 and burn_rate < saldo_atual * 0.3:
        score_risco = 10
    elif saldo_atual > 0:
        score_risco = 5
    else:
        score_risco = 0
    
    # Score total (0-100)
    score_total = score_liquidez + score_relacionamentos + score_tendencias + score_atividade + score_risco
    
    # Detalhamento
    detalhamento = {
        'Liquidez': score_liquidez,
        'Relacionamentos': score_relacionamentos,
        'Tendências': score_tendencias,
        'Atividade': score_atividade,
        'Risco': score_risco,
        'Total': score_total
    }
    
    return score_total, detalhamento

def main():
    """Função principal"""
    st.markdown('<h1 class="main-header">🏦 Dashboard Santander - Análise de CNPJs</h1>', unsafe_allow_html=True)
    
    # Carregar dados
    df_infos, df_transacoes = load_data()
    
    if df_infos is None or df_transacoes is None:
        st.error("Não foi possível carregar os dados. Verifique se os arquivos estão na pasta correta.")
        return
    
    # Sidebar para navegação
    st.sidebar.title("📊 Navegação")
    page = st.sidebar.radio(
        "Escolha uma página:",
        ["Dashboard Geral", "Análise Individual", "Assistente IA"]
    )
    
    # Navegação entre páginas
    if page == "Dashboard Geral":
        dashboard_geral(df_infos, df_transacoes)
    elif page == "Análise Individual":
        analise_individual(df_infos, df_transacoes)
    elif page == "Assistente IA":
        assistente_ia(df_infos, df_transacoes)

def dashboard_geral(df_infos, df_transacoes):
    """Dashboard geral com visão de todos os CNPJs"""
    
    st.header("📊 Dashboard Geral")
    
    # KPIs principais
    st.subheader("📈 Indicadores Principais")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_cnpjs = df_infos['ID'].nunique()
        st.metric("Total de CNPJs", f"{total_cnpjs:,.0f}".replace(",", "."))
    
    with col2:
        total_transacoes = len(df_transacoes)
        st.metric("Total de Transações", f"{total_transacoes:,.0f}".replace(",", "."))
    
    with col3:
        volume_total = df_transacoes['VL'].sum()
        st.metric("Volume Total", format_currency(volume_total))
    
    with col4:
        faturamento_medio = df_infos.drop_duplicates(subset=['ID'])['VL_FATU'].mean()
        st.metric("Faturamento Médio", format_currency(faturamento_medio))
    
    # Visualizações principais
    st.divider()
    st.subheader("📊 Análises Principais")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏭 Distribuição por Setor")
        
        # Dropdown informativo para setores
        with st.expander("ℹ️ Sobre a Distribuição por Setor", expanded=False):
            st.markdown("""
            **O que observar:**
            - 🏭 **Concentração setorial**: Quais setores dominam a carteira
            - 📊 **Diversificação**: Carteira bem distribuída ou concentrada
            - 🎯 **Oportunidades**: Setores com poucos clientes
            - 📈 **Potencial**: Setores em crescimento
            
            **Para o Santander:** Setores diversificados reduzem risco sistêmico. 
            Concentração em poucos setores pode ser estratégica mas aumenta risco.
            """)
        
        # Remover duplicatas para análise correta
        df_unique_setores = df_infos.drop_duplicates(subset=['ID']).copy()
        
        setor_counts = df_unique_setores['DS_CNAE'].value_counts().head(10)
        
        fig = px.bar(
            x=setor_counts.values,
            y=setor_counts.index,
            orientation='h',
            title="Top 10 Setores por Quantidade de CNPJs",
            color=setor_counts.values,
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=400, yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True, key="setores_chart")
    
    with col2:
        st.subheader("💰 Top 15 Empresas por Faturamento")
        
        # Dropdown informativo para top empresas
        with st.expander("ℹ️ Sobre o Top 15 Empresas", expanded=False):
            st.markdown("""
            **O que observar:**
            - 🏆 **Empresas líderes**: Maiores faturamentos da carteira
            - 💰 **Concentração**: Quanto do faturamento total essas empresas representam
            - 📈 **Potencial**: Empresas com maior capacidade de crédito
            - 🎯 **Estratégia**: Foco em clientes premium
            
            **Para o Santander:** Empresas com maior faturamento são candidatas 
            naturais para produtos premium e maiores limites de crédito.
            """)
        
        # Remover duplicatas e mostrar top 15
        df_unique_fatu = df_infos.drop_duplicates(subset=['ID']).copy()
        top_empresas = df_unique_fatu.nlargest(15, 'VL_FATU')[['ID', 'VL_FATU']].copy()
        top_empresas['VL_FATU'] = top_empresas['VL_FATU'].apply(format_currency)
        top_empresas.columns = ['CNPJ', 'Faturamento']
        
        st.dataframe(top_empresas, use_container_width=True)
    
    # Visualizações avançadas
    st.divider()
    st.subheader("🔍 Visualizações Avançadas")
    
    # Gráfico de Maiores Fluxos
    st.subheader("💰 Maiores Fluxos de Transações")
    
    # Dropdown informativo para maiores fluxos
    with st.expander("ℹ️ Sobre os Maiores Fluxos", expanded=False):
        st.markdown("""
        **O que observar:**
        - 💰 **Fluxos principais**: Maiores movimentações de dinheiro entre empresas
        - 🔄 **Relacionamentos**: Empresas com maior volume de transações
        - 📈 **Concentração**: Poucos relacionamentos grandes vs muitos pequenos
        - 🎯 **Hubs comerciais**: Empresas que centralizam muitas transações
        
        **Para o Santander:** Identifica empresas-chave na rede comercial. 
        Relacionamentos com alto volume podem ser estratégicos para produtos de crédito.
        """)
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        top_n = st.slider("Número de maiores fluxos:", 5, 30, 15)
    
    with col1:
        # Calcular maiores fluxos
        fluxos = df_transacoes.groupby(['ID_PGTO', 'ID_RCBE'])['VL'].sum().reset_index()
        fluxos = fluxos.sort_values('VL', ascending=False).head(top_n)
        
        # Criar labels para os fluxos
        fluxos['Fluxo'] = fluxos['ID_PGTO'] + ' → ' + fluxos['ID_RCBE']
        
        fig_fluxos = px.bar(
            fluxos,
            x='Fluxo',
            y='VL',
            title=f"Top {top_n} Maiores Fluxos de Transações",
            color='VL',
            color_continuous_scale='Blues'
        )
        fig_fluxos.update_layout(
            height=500,
            xaxis_title="Fluxo (Pagador → Recebedor)",
            yaxis_title="Valor Total (R$)",
            xaxis_tickangle=45
        )
        fig_fluxos.update_yaxes(tickformat='R$ ,.0f')
        st.plotly_chart(fig_fluxos, use_container_width=True, key="fluxos_chart")
    
    # Análise de Risco por Setor
    st.subheader("⚠️ Análise de Risco por Setor")
    
    risk_fig = create_sector_analysis(df_infos, df_transacoes)
    st.plotly_chart(risk_fig, use_container_width=True, key="risco_setor_chart")
    
    # Explicação detalhada dos cálculos (após a visualização)
    with st.expander("ℹ️ Como funciona a Análise de Risco por Setor", expanded=False):
        st.markdown("""
        **O que observar:**
        - 📊 **Faturamento vs Volume**: Relação entre faturamento médio e volume de transações por setor
        - 💰 **Tamanho dos pontos**: Volume total de transações do setor
        - 📈 **Posição no gráfico**: Setores no canto superior direito = maiores e mais ativos
        - 🎯 **Concentração**: Poucos pontos grandes vs muitos pequenos
        
        **Para o Santander:** Setores com alto faturamento e volume são mais seguros para crédito. 
        Setores pequenos ou com baixo volume podem ter maior risco.
        """)
    
    
    # Heatmap temporal
    st.subheader("📅 Heatmap Temporal de Transações")
    
    # Dropdown informativo para heatmap
    with st.expander("ℹ️ Sobre o Heatmap Temporal", expanded=False):
        st.markdown("""
        **O que observar:**
        - 📅 **Padrões temporais**: Dias da semana e meses com mais atividade
        - 🔄 **Sazonalidade**: Variações mensais e semanais
        - 📈 **Tendências**: Crescimento ou declínio ao longo do tempo
        - 🎯 **Oportunidades**: Períodos de baixa atividade para campanhas
        
        **Para o Santander:** Identifica melhores momentos para oferecer produtos 
        e entender padrões de fluxo de caixa dos clientes.
        """)
    
    heatmap_fig = create_heatmap_temporal(df_transacoes)
    st.plotly_chart(heatmap_fig, use_container_width=True, key="heatmap_chart")

def assistente_ia(df_infos, df_transacoes):
    """Página do Assistente IA com sistema RAG"""
    
    st.header("🤖 Assistente de Análise Santander")
    
    # Armazenar dados no session state para o RAG
    st.session_state.df_infos = df_infos
    st.session_state.df_transacoes = df_transacoes
    
    # Explicação sobre o assistente
    st.markdown("""
    ### 🧠 Como funciona o Assistente IA
    
    O **Assistente de Análise Santander** é um sistema inteligente que combina:
    
    - 🤖 **IA Generativa (ChatGPT-4)**: Para respostas naturais e insights avançados
    - 📊 **RAG (Retrieval-Augmented Generation)**: Acesso inteligente aos dados dos CNPJs
    - 🎯 **Contexto Específico**: Análise baseada nos dados reais da carteira
    
    **Você pode perguntar sobre:**
    - 📈 Análises gerais da carteira
    - 🔍 Insights específicos de CNPJs
    - ⚠️ Identificação de riscos
    - 💡 Oportunidades de negócio
    - 📊 Comparações e rankings
    """)
    
    # Interface do chat
    create_chat_interface()

def analise_individual(df_infos, df_transacoes):
    """Análise individual de CNPJ específico"""
    
    st.header("🔍 Análise Individual")
    
    # Seleção de CNPJ
    cnpjs_disponiveis = sorted(df_infos['ID'].unique())
    cnpj_selecionado = st.selectbox(
        "Selecione um CNPJ para análise:",
        cnpjs_disponiveis,
        key="cnpj_selector"
    )
    
    # Armazenar CNPJ selecionado no session state para o RAG
    st.session_state.cnpj_selecionado = cnpj_selecionado
    
    if not cnpj_selecionado:
        st.warning("Selecione um CNPJ para continuar.")
        return
    
    # Dados do CNPJ selecionado
    dados_cnpj = df_infos[df_infos['ID'] == cnpj_selecionado].copy()
    transacoes_cnpj = df_transacoes[
        (df_transacoes['ID_PGTO'] == cnpj_selecionado) | 
        (df_transacoes['ID_RCBE'] == cnpj_selecionado)
    ].copy()
    
    if len(dados_cnpj) == 0:
        st.error("CNPJ não encontrado nos dados.")
        return
    
    # Informações básicas
    st.subheader(f"📋 Informações do CNPJ: {cnpj_selecionado}")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        saldo_atual = dados_cnpj['VL_SLDO'].iloc[-1]
        st.metric("Saldo Atual", format_currency(saldo_atual))
    
    with col2:
        faturamento = dados_cnpj['VL_FATU'].iloc[0]  # Faturamento é igual para todos os meses
        st.metric("Faturamento", format_currency(faturamento))
    
    with col3:
        setor = dados_cnpj['DS_CNAE'].iloc[0]
        st.metric("Setor", setor)
    
    with col4:
        idade_meses = len(dados_cnpj)
        st.metric("Idade (Meses)", idade_meses)
    
    # Análise de fluxo de caixa
    st.subheader("💰 Análise de Fluxo de Caixa")
    
    # Dropdown informativo para fluxo de caixa
    with st.expander("ℹ️ Sobre o Fluxo de Caixa", expanded=False):
        st.markdown("""
        **O que observar:**
        - 📈 **Tendência**: Saldo crescendo ou diminuindo ao longo do tempo
        - 🔄 **Sazonalidade**: Padrões mensais de entrada e saída
        - 💰 **Estabilidade**: Variações grandes ou pequenas no saldo
        - 🎯 **Pontos críticos**: Meses com quedas significativas
        
        **Para o Santander:** Fluxo positivo e estável indica boa saúde financeira. 
        Variações grandes podem indicar necessidade de crédito sazonal.
        """)
    
    if len(dados_cnpj) > 1:
        dados_cnpj_sorted = dados_cnpj.sort_values('DT_REFE')
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dados_cnpj_sorted['DT_REFE'],
            y=dados_cnpj_sorted['VL_SLDO'],
            mode='lines+markers',
            name='Saldo',
            line=dict(color='#e60012', width=3),
            marker=dict(size=8)
        ))
        
        fig.update_layout(
            title="Evolução do Saldo",
            xaxis_title="Data",
            yaxis_title="Saldo (R$)",
            height=400
        )
        fig.update_yaxes(tickformat='R$ ,.0f')
        st.plotly_chart(fig, use_container_width=True)
    
    # Rede de relacionamentos
    st.subheader("🌐 Rede de Relacionamentos")
    
    # Dropdown informativo para rede de relacionamentos
    with st.expander("ℹ️ Sobre a Rede de Relacionamentos", expanded=False):
        st.markdown("""
        **O que observar:**
        - 🔗 **Conectividade**: Quantos relacionamentos comerciais a empresa tem
        - 💰 **Volume**: Valor total das transações com cada parceiro
        - 📊 **Concentração**: Poucos parceiros grandes vs muitos pequenos
        - 🎯 **Diversificação**: Relacionamentos em diferentes setores
        
        **Para o Santander:** Empresas bem conectadas têm menor risco. 
        Diversificação de parceiros indica estabilidade comercial.
        """)
    
    # Análise de pagamentos e recebimentos
    pagamentos = transacoes_cnpj[transacoes_cnpj['ID_PGTO'] == cnpj_selecionado]
    recebimentos = transacoes_cnpj[transacoes_cnpj['ID_RCBE'] == cnpj_selecionado]
    
    if len(pagamentos) > 0 or len(recebimentos) > 0:
        # Calcular estatísticas de relacionamentos
        num_pagamentos = len(pagamentos['ID_RCBE'].unique())
        num_recebimentos = len(recebimentos['ID_PGTO'].unique())
        volume_pagamentos = pagamentos['VL'].sum()
        volume_recebimentos = recebimentos['VL'].sum()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Parceiros (Pagamentos)", num_pagamentos)
        
        with col2:
            st.metric("Parceiros (Recebimentos)", num_recebimentos)
        
        with col3:
            st.metric("Volume Pagamentos", format_currency(volume_pagamentos))
        
        with col4:
            st.metric("Volume Recebimentos", format_currency(volume_recebimentos))
        
        # Calcular HHI para concentração
        def calculate_hhi(values):
            if len(values) == 0:
                return 0
            total = sum(values)
            if total == 0:
                return 0
            return sum((v/total)**2 for v in values)
        
        hhi_pagamento = calculate_hhi(pagamentos.groupby('ID_RCBE')['VL'].sum().values)
        hhi_recebimento = calculate_hhi(recebimentos.groupby('ID_PGTO')['VL'].sum().values)
        hhi_medio = (hhi_pagamento + hhi_recebimento) / 2
        
        # Exibir HHI de forma destacada
        st.markdown("#### 📊 Índice de Concentração (HHI)")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("HHI Pagamentos", f"{hhi_pagamento:.3f}")
        
        with col2:
            st.metric("HHI Recebimentos", f"{hhi_recebimento:.3f}")
        
        with col3:
            st.metric("HHI Médio", f"{hhi_medio:.3f}")
        
        # Explicação do HHI
        with st.expander("ℹ️ Como funciona o Índice de Concentração (HHI)", expanded=False):
            st.markdown("""
            **O que é o HHI:**
            - 📊 **Herfindahl-Hirschman Index**: Mede concentração de relacionamentos
            - 🔢 **Escala**: 0 (perfeitamente diversificado) a 1 (totalmente concentrado)
            - 📈 **Interpretação**: 
              - 0.0-0.3: Baixa concentração (bom)
              - 0.3-0.6: Concentração moderada
              - 0.6-1.0: Alta concentração (risco)
            
            **Para o Santander:** HHI baixo indica empresa diversificada e menos dependente 
            de poucos clientes/fornecedores. HHI alto indica risco de concentração.
            """)
        
        # Tabelas de relacionamentos
        if len(pagamentos) > 0:
            st.markdown("#### 💸 Relações de Pagamento")
            
            # Calcular estatísticas por parceiro
            pagamentos_stats = pagamentos.groupby('ID_RCBE').agg({
                'VL': ['sum', 'count', 'mean'],
                'DS_TRAN': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'N/A'
            }).round(2)
            
            pagamentos_stats.columns = ['Valor_Total', 'Qtd_Transacoes', 'Valor_Medio', 'Forma_Mais_Usada']
            pagamentos_stats = pagamentos_stats.sort_values('Valor_Total', ascending=False)
            
            # Calcular z-score para importância
            valores = pagamentos_stats['Valor_Total'].values
            if len(valores) > 1:
                z_scores = (valores - np.mean(valores)) / np.std(valores)
                pagamentos_stats['Importancia_ZScore'] = z_scores.round(2)
            else:
                pagamentos_stats['Importancia_ZScore'] = 0
            
            # Preparar dados para exibição
            pagamentos_display = pagamentos_stats.copy()
            pagamentos_display['Valor_Total'] = pagamentos_display['Valor_Total'].apply(format_currency)
            pagamentos_display['Valor_Medio'] = pagamentos_display['Valor_Medio'].apply(format_currency)
            pagamentos_display = pagamentos_display.reset_index()
            pagamentos_display.columns = ['CNPJ_Parceiro', 'Valor_Total', 'Qtd_Transacoes', 'Valor_Medio', 'Forma_Mais_Usada', 'Importancia_ZScore']
            
            st.dataframe(pagamentos_display, use_container_width=True)
        
        if len(recebimentos) > 0:
            st.markdown("#### 💰 Relações de Recebimento")
            
            # Calcular estatísticas por parceiro
            recebimentos_stats = recebimentos.groupby('ID_PGTO').agg({
                'VL': ['sum', 'count', 'mean'],
                'DS_TRAN': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'N/A'
            }).round(2)
            
            recebimentos_stats.columns = ['Valor_Total', 'Qtd_Transacoes', 'Valor_Medio', 'Forma_Mais_Usada']
            recebimentos_stats = recebimentos_stats.sort_values('Valor_Total', ascending=False)
            
            # Calcular z-score para importância
            valores = recebimentos_stats['Valor_Total'].values
            if len(valores) > 1:
                z_scores = (valores - np.mean(valores)) / np.std(valores)
                recebimentos_stats['Importancia_ZScore'] = z_scores.round(2)
            else:
                recebimentos_stats['Importancia_ZScore'] = 0
            
            # Preparar dados para exibição
            recebimentos_display = recebimentos_stats.copy()
            recebimentos_display['Valor_Total'] = recebimentos_display['Valor_Total'].apply(format_currency)
            recebimentos_display['Valor_Medio'] = recebimentos_display['Valor_Medio'].apply(format_currency)
            recebimentos_display = recebimentos_display.reset_index()
            recebimentos_display.columns = ['CNPJ_Parceiro', 'Valor_Total', 'Qtd_Transacoes', 'Valor_Medio', 'Forma_Mais_Usada', 'Importancia_ZScore']
            
            st.dataframe(recebimentos_display, use_container_width=True)
        
        # Explicação do Z-Score
        with st.expander("ℹ️ Como funciona o Sistema de Importância (Z-Score)", expanded=False):
            st.markdown("""
            **O que é o Z-Score:**
            - 📊 **Z-Score**: Mede quantos desvios padrão um valor está da média
            - 🔢 **Escala**: Valores positivos = acima da média, negativos = abaixo
            - 📈 **Interpretação**:
              - Z-Score > 1: Relacionamento muito importante (top 16%)
              - Z-Score 0-1: Relacionamento importante (média-alta)
              - Z-Score -1-0: Relacionamento normal (média-baixa)
              - Z-Score < -1: Relacionamento pouco importante (bottom 16%)
            
            **Para o Santander:** Z-Score alto indica relacionamentos comerciais mais 
            estratégicos para crédito e investimento.
            """)
    
    else:
        st.info("Nenhuma transação encontrada para este CNPJ.")
    
    # Análise de formas de pagamento
    if len(transacoes_cnpj) > 0:
        st.subheader("💳 Análise de Formas de Pagamento")
        
        # Dropdown informativo para formas de pagamento
        with st.expander("ℹ️ Sobre as Formas de Pagamento", expanded=False):
            st.markdown("""
            **O que observar:**
            - 💳 **Diversificação**: Uso de diferentes tipos de transação
            - 📊 **Padrões**: Formas mais utilizadas para pagamentos vs recebimentos
            - 💰 **Volume**: Valor médio por tipo de transação
            - 🎯 **Eficiência**: Formas mais eficientes para cada operação
            
            **Para o Santander:** Entender preferências de pagamento ajuda a oferecer 
            produtos adequados e identificar oportunidades de digitalização.
            """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### 💸 Formas de Pagamento")
            
            if len(pagamentos) > 0:
                formas_pagamento = pagamentos['DS_TRAN'].value_counts()
                
                fig_pizza_paga = px.pie(
                    values=formas_pagamento.values,
                    names=formas_pagamento.index,
                    title="Distribuição por Forma de Pagamento"
                )
                fig_pizza_paga.update_layout(height=400)
                st.plotly_chart(fig_pizza_paga, use_container_width=True)
                
                # Gráfico de barras por volume
                volume_por_forma = pagamentos.groupby('DS_TRAN')['VL'].sum().sort_values(ascending=False)
                
                fig_barras_paga = px.bar(
                    x=volume_por_forma.index,
                    y=volume_por_forma.values,
                    title="Volume por Forma de Pagamento",
                    color=volume_por_forma.values,
                    color_continuous_scale='Blues'
                )
                fig_barras_paga.update_layout(height=400)
                fig_barras_paga.update_yaxes(tickformat='R$ ,.0f')
                st.plotly_chart(fig_barras_paga, use_container_width=True)
            else:
                st.info("Nenhuma transação de pagamento encontrada.")
        
        with col2:
            st.markdown("##### 💰 Formas de Recebimento")
            
            if len(recebimentos) > 0:
                formas_recebimento = recebimentos['DS_TRAN'].value_counts()
                
                fig_pizza_recebe = px.pie(
                    values=formas_recebimento.values,
                    names=formas_recebimento.index,
                    title="Distribuição por Forma de Recebimento"
                )
                fig_pizza_recebe.update_layout(height=400)
                st.plotly_chart(fig_pizza_recebe, use_container_width=True)
                
                # Gráfico de barras por volume
                volume_por_forma = recebimentos.groupby('DS_TRAN')['VL'].sum().sort_values(ascending=False)
                
                fig_barras_recebe = px.bar(
                    x=volume_por_forma.index,
                    y=volume_por_forma.values,
                    title="Volume por Forma de Recebimento",
                    color=volume_por_forma.values,
                    color_continuous_scale='Greens'
                )
                fig_barras_recebe.update_layout(height=400)
                fig_barras_recebe.update_yaxes(tickformat='R$ ,.0f')
                st.plotly_chart(fig_barras_recebe, use_container_width=True)
            else:
                st.info("Nenhuma transação de recebimento encontrada.")
    
    # Progresso do Saldo
    st.subheader("📈 Progresso do Saldo")
    
    # Dropdown informativo para progresso do saldo
    with st.expander("ℹ️ Sobre o Progresso do Saldo", expanded=False):
        st.markdown("""
        **O que observar:**
        - 📈 **Tendência**: Saldo crescendo ou diminuindo ao longo dos meses
        - 🔄 **Variações**: Meses com grandes mudanças (positivas ou negativas)
        - 💰 **Estabilidade**: Padrão consistente ou volátil
        - 🎯 **Pontos críticos**: Meses com quedas significativas
        
        **Para o Santander:** Progresso positivo indica boa gestão financeira. 
        Variações grandes podem indicar necessidade de crédito ou oportunidades de investimento.
        """)
    
    if len(dados_cnpj) > 0:
        saldo_fig, dados_saldo = create_saldo_progress_chart(df_infos, cnpj_selecionado)
        st.plotly_chart(saldo_fig, use_container_width=True)
        
        # Métricas de resumo do progresso
        if len(dados_saldo) > 0:
            saldo_inicial = dados_saldo['VL_SLDO'].iloc[0]
            saldo_final = dados_saldo['VL_SLDO'].iloc[-1]
            variacao_total = saldo_final - saldo_inicial
            meses_positivos = len(dados_saldo[dados_saldo['Delta'] > 0])
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Saldo Inicial", format_currency(saldo_inicial))
            
            with col2:
                st.metric("Saldo Final", format_currency(saldo_final))
            
            with col3:
                st.metric("Variação Total", format_currency(variacao_total))
            
            with col4:
                st.metric("Meses Positivos", f"{meses_positivos}/{len(dados_saldo)}")
    
    # Indicadores de Liquidez e Risco
    st.subheader("⚠️ Indicadores de Liquidez e Risco")
    
    # Dropdown informativo para indicadores de liquidez
    with st.expander("ℹ️ Sobre os Indicadores de Liquidez", expanded=False):
        st.markdown("""
        **O que observar:**
        - 🔥 **Burn Rate**: Taxa de consumo de capital por mês
        - ⏰ **Runway**: Quantos meses a empresa tem antes de ficar sem dinheiro
        - 🚨 **Status de Caixa**: Indicador de alerta para stress financeiro
        - 📊 **Risco de Liquidez**: Classificação do risco baseada no runway
        
        **Para o Santander:** Empresas com runway baixo precisam de crédito urgente. 
        Burn rate alto pode indicar problemas operacionais ou crescimento acelerado.
        """)
    
    if len(dados_saldo) > 0:
        # Calcular indicadores de liquidez
        saldo_atual = dados_saldo['VL_SLDO'].iloc[-1]
        
        # Burn rate (variação média mensal negativa)
        deltas = dados_saldo['Delta'].dropna()
        burn_rate_mes = abs(deltas[deltas < 0].mean()) if len(deltas[deltas < 0]) > 0 else 0
        
        # Runway
        runway_meses = saldo_atual / burn_rate_mes if burn_rate_mes > 0 else float('inf')
        
        # Flag de stress de caixa
        flag_stress_caixa = (
            saldo_atual < 0 or  # Saldo negativo
            runway_meses < 3 or  # Menos de 3 meses de runway
            burn_rate_mes > saldo_atual * 0.5  # Burn rate muito alto
        )
        
        # Calcular evolução mensal dos indicadores
        dados_evolucao = dados_saldo.copy()
        dados_evolucao['Burn_Rate_Mensal'] = dados_evolucao['Delta'].abs()
        dados_evolucao['Burn_Rate_Mensal'] = dados_evolucao['Burn_Rate_Mensal'].replace(0, np.nan)
        
        # Calcular runway mensal
        dados_evolucao['Runway_Mensal'] = dados_evolucao['VL_SLDO'] / dados_evolucao['Burn_Rate_Mensal']
        dados_evolucao['Runway_Mensal'] = dados_evolucao['Runway_Mensal'].replace([np.inf, -np.inf], np.nan)
        
        # Calcular tendências
        burn_rate_tendencia = dados_evolucao['Burn_Rate_Mensal'].dropna()
        runway_tendencia = dados_evolucao['Runway_Mensal'].dropna()
        
        if len(burn_rate_tendencia) > 1:
            burn_rate_crescimento = burn_rate_tendencia.iloc[-1] - burn_rate_tendencia.iloc[0]
            burn_rate_tendencia_texto = "📈 Aumentando" if burn_rate_crescimento > 0 else "📉 Diminuindo" if burn_rate_crescimento < 0 else "➡️ Estável"
        else:
            burn_rate_tendencia_texto = "➡️ Estável"
        
        if len(runway_tendencia) > 1:
            runway_crescimento = runway_tendencia.iloc[-1] - runway_tendencia.iloc[0]
            runway_tendencia_texto = "📈 Melhorando" if runway_crescimento > 0 else "📉 Piorando" if runway_crescimento < 0 else "➡️ Estável"
        else:
            runway_tendencia_texto = "➡️ Estável"
        
        # Exibir métricas com tendências
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Burn Rate Mensal", 
                format_currency(burn_rate_mes),
                delta=f"{burn_rate_tendencia_texto}",
                help="Taxa média de consumo de capital por mês"
            )
        
        with col2:
            if runway_meses == float('inf'):
                runway_display = "∞"
                delta_runway = runway_tendencia_texto
            else:
                runway_display = f"{runway_meses:.1f}"
                delta_runway = runway_tendencia_texto
            
            st.metric(
                "Runway (Meses)", 
                runway_display,
                delta=delta_runway,
                help="Meses restantes antes de ficar sem dinheiro"
            )
        
        with col3:
            stress_status = "🚨 ALERTA" if flag_stress_caixa else "✅ NORMAL"
            st.metric(
                "Status de Caixa", 
                stress_status,
                help="Indicador de stress financeiro"
            )
        
        with col4:
            # Indicador visual do risco
            if runway_meses == float('inf'):
                risco_color = "🟢"
                risco_text = "BAIXO"
            elif runway_meses >= 12:
                risco_color = "🟢"
                risco_text = "BAIXO"
            elif runway_meses >= 6:
                risco_color = "🟡"
                risco_text = "MÉDIO"
            elif runway_meses >= 3:
                risco_color = "🟠"
                risco_text = "ALTO"
            else:
                risco_color = "🔴"
                risco_text = "CRÍTICO"
            
            st.metric(
                "Risco de Liquidez", 
                f"{risco_color} {risco_text}",
                help="Classificação do risco baseada no runway"
            )
        
        # Gráfico de evolução dos indicadores
        st.markdown("#### 📈 Evolução dos Indicadores de Liquidez")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Gráfico de Burn Rate mensal
            fig_burn_evolucao = go.Figure()
            
            fig_burn_evolucao.add_trace(go.Scatter(
                x=dados_evolucao['DT_REFE'],
                y=dados_evolucao['Burn_Rate_Mensal'],
                mode='lines+markers',
                name='Burn Rate Mensal',
                line=dict(color='red', width=3),
                marker=dict(size=8)
            ))
            
            fig_burn_evolucao.update_layout(
                title="Evolução do Burn Rate",
                xaxis_title="Mês",
                yaxis_title="Burn Rate (R$)",
                height=400
            )
            fig_burn_evolucao.update_yaxes(tickformat='R$ ,.0f')
            st.plotly_chart(fig_burn_evolucao, use_container_width=True, key="burn_evolucao_chart")
        
        with col2:
            # Gráfico de Runway mensal
            fig_runway_evolucao = go.Figure()
            
            fig_runway_evolucao.add_trace(go.Scatter(
                x=dados_evolucao['DT_REFE'],
                y=dados_evolucao['Runway_Mensal'],
                mode='lines+markers',
                name='Runway Mensal',
                line=dict(color='blue', width=3),
                marker=dict(size=8)
            ))
            
            # Adicionar linha de referência para 3 meses
            fig_runway_evolucao.add_hline(y=3, line_dash="dash", line_color="red", 
                                        annotation_text="Limite Crítico (3 meses)")
            
            fig_runway_evolucao.update_layout(
                title="Evolução do Runway",
                xaxis_title="Mês",
                yaxis_title="Runway (Meses)",
                height=400
            )
            st.plotly_chart(fig_runway_evolucao, use_container_width=True, key="runway_evolucao_chart")
        
        # Explicação detalhada dos cálculos
        with st.expander("🔍 Detalhes dos Cálculos de Liquidez", expanded=False):
            st.markdown("""
            **Metodologia Completa:**
            
            **1. Burn Rate Mensal:**
            - **Cálculo**: Pega todas as variações mensais do saldo (Delta = Saldo_mês_atual - Saldo_mês_anterior)
            - **Filtro**: Considera apenas meses com consumo (Delta < 0)
            - **Fórmula**: Burn Rate = |Média dos Deltas Negativos|
            - **Exemplo**: Se Delta = [-1000, -2000, -1500], então Burn Rate = |-1500| = R$ 1.500/mês
            - **Interpretação**: Quanto a empresa "queima" de capital por mês
            
            **2. Runway (Meses Restantes):**
            - **Fórmula**: Runway = Saldo Atual ÷ Burn Rate Mensal
            - **Exemplo**: Saldo = R$ 15.000, Burn Rate = R$ 1.500 → Runway = 10 meses
            - **Casos especiais**: 
              - Se Burn Rate = 0: Runway = ∞ (empresa não consome capital)
              - Se Saldo < 0: Runway = 0 (já está negativo)
            - **Interpretação**: Tempo de sobrevivência com capital atual
            
            **3. Status de Caixa:**
            - **Critérios de ALERTA** (qualquer um verdadeiro):
              - Saldo atual < 0
              - Runway < 3 meses
              - Burn Rate > 50% do saldo atual
            - **Exemplo**: Saldo = R$ 5.000, Burn Rate = R$ 3.000 → ALERTA (Burn Rate > 50%)
            - **Caso contrário**: ✅ NORMAL
            
            **4. Risco de Liquidez:**
            - **Classificação baseada no Runway**:
              - 🟢 **BAIXO**: Runway ≥ 12 meses (situação confortável)
              - 🟡 **MÉDIO**: Runway 6-12 meses (atenção necessária)
              - 🟠 **ALTO**: Runway 3-6 meses (crédito urgente)
              - 🔴 **CRÍTICO**: Runway < 3 meses (situação crítica)
            
            **5. Tendências:**
            - **Burn Rate**: Compara último mês vs primeiro mês
              - 📈 Aumentando: Burn Rate crescendo (piorando)
              - 📉 Diminuindo: Burn Rate caindo (melhorando)
            - **Runway**: Compara último mês vs primeiro mês
              - 📈 Melhorando: Runway crescendo (mais tempo)
              - 📉 Piorando: Runway diminuindo (menos tempo)
            """)
        
    else:
        st.info("Dados insuficientes para calcular indicadores de liquidez.")
    
    # Análise de Tendências (Roll3)
    st.subheader("📈 Análise de Tendências (Roll3)")
    
    # Dropdown informativo para Roll3
    with st.expander("ℹ️ Sobre a Análise Roll3", expanded=False):
        st.markdown("""
        **O que é Roll3:**
        - 📊 **Rolling 3-period average**: Média móvel de 3 períodos
        - 🔄 **Suavização**: Remove ruído e mostra tendências reais
        - 📈 **Comparação**: Roll3 vs valores originais mostra estabilidade
        - 🎯 **Padrões**: Identifica tendências de longo prazo
        
        **Para o Santander:** Roll3 ajuda a identificar se mudanças são temporárias 
        ou parte de uma tendência consistente. Importante para decisões de crédito.
        """)
    
    if len(dados_saldo) > 0:
        # Calcular Roll3 para saldo
        dados_saldo_sorted = dados_saldo.sort_values('DT_REFE')
        dados_saldo_sorted['Saldo_Roll3'] = dados_saldo_sorted['VL_SLDO'].rolling(window=3, min_periods=1).mean()
        
        # Calcular Roll3 para burn rate
        dados_saldo_sorted['Burn_Rate_Roll3'] = dados_saldo_sorted['Delta'].abs().rolling(window=3, min_periods=1).mean()
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Gráfico Saldo vs Roll3
            fig_saldo_roll3 = go.Figure()
            
            fig_saldo_roll3.add_trace(go.Scatter(
                x=dados_saldo_sorted['DT_REFE'],
                y=dados_saldo_sorted['VL_SLDO'],
                mode='lines+markers',
                name='Saldo Original',
                line=dict(color='blue', width=2)
            ))
            
            fig_saldo_roll3.add_trace(go.Scatter(
                x=dados_saldo_sorted['DT_REFE'],
                y=dados_saldo_sorted['Saldo_Roll3'],
                mode='lines+markers',
                name='Saldo Roll3',
                line=dict(color='red', width=3, dash='dash')
            ))
            
            fig_saldo_roll3.update_layout(
                title="Saldo vs Roll3 (Média Móvel)",
                xaxis_title="Data",
                yaxis_title="Saldo (R$)",
                height=400
            )
            fig_saldo_roll3.update_yaxes(tickformat='R$ ,.0f')
            st.plotly_chart(fig_saldo_roll3, use_container_width=True)
        
        with col2:
            # Gráfico Burn Rate vs Roll3
            fig_burn_roll3 = go.Figure()
            
            fig_burn_roll3.add_trace(go.Scatter(
                x=dados_saldo_sorted['DT_REFE'],
                y=dados_saldo_sorted['Delta'].abs(),
                mode='lines+markers',
                name='Burn Rate Original',
                line=dict(color='orange', width=2)
            ))
            
            fig_burn_roll3.add_trace(go.Scatter(
                x=dados_saldo_sorted['DT_REFE'],
                y=dados_saldo_sorted['Burn_Rate_Roll3'],
                mode='lines+markers',
                name='Burn Rate Roll3',
                line=dict(color='red', width=3, dash='dash')
            ))
            
            fig_burn_roll3.update_layout(
                title="Burn Rate vs Roll3 (Média Móvel)",
                xaxis_title="Data",
                yaxis_title="Burn Rate (R$)",
                height=400
            )
            fig_burn_roll3.update_yaxes(tickformat='R$ ,.0f')
            st.plotly_chart(fig_burn_roll3, use_container_width=True)
        
        # Métricas Roll3
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            saldo_roll3_atual = dados_saldo_sorted['Saldo_Roll3'].iloc[-1]
            st.metric("Saldo Roll3 Atual", format_currency(saldo_roll3_atual))
        
        with col2:
            burn_rate_roll3_atual = dados_saldo_sorted['Burn_Rate_Roll3'].iloc[-1]
            st.metric("Burn Rate Roll3", format_currency(burn_rate_roll3_atual))
        
        with col3:
            variacao_roll3 = dados_saldo_sorted['Saldo_Roll3'].iloc[-1] - dados_saldo_sorted['Saldo_Roll3'].iloc[0]
            st.metric("Variação Roll3", format_currency(variacao_roll3))
        
        with col4:
            estabilidade = 1 - (dados_saldo_sorted['Saldo_Roll3'].std() / dados_saldo_sorted['Saldo_Roll3'].mean()) if dados_saldo_sorted['Saldo_Roll3'].mean() != 0 else 0
            st.metric("Estabilidade Roll3", f"{estabilidade:.2f}")
    
    # Análise Avançada de Variáveis
    st.subheader("📊 Análise Avançada de Variáveis")
    
    # Dropdown informativo para análise avançada
    with st.expander("ℹ️ Sobre a Análise Avançada", expanded=False):
        st.markdown("""
        **Variáveis Calculadas:**
        - 🌱 **Momento de Vida**: Estágio atual da empresa (Iniciante, Desenvolvimento, Madura, Declínio)
        - 💚 **Saúde da Empresa**: Score 0-100 da saúde financeira geral
        - ⚠️ **Risco de Dependência**: Score 0-100 do risco de concentração com parceiros
        
        **Evolução Mensal**: Cada variável é calculada mês a mês para mostrar tendências.
        """)
    
    # Calcular variáveis para cada mês
    dados_cnpj = df_infos[df_infos['ID'] == cnpj_selecionado].copy()
    dados_cnpj = dados_cnpj.sort_values('DT_REFE')
    
    evolucao_dados = []
    for _, row in dados_cnpj.iterrows():
        mes = row['DT_REFE']
        
        # Calcular variáveis para este mês específico
        dados_mes = dados_cnpj[dados_cnpj['DT_REFE'] <= mes]
        
        momento, score_momento = calcular_momento_vida(dados_mes, cnpj_selecionado)
        saude_score, saude_cat = calcular_saude_empresa(dados_mes, df_transacoes, cnpj_selecionado)
        risco_score, risco_cat = calcular_risco_dependencia(df_transacoes, cnpj_selecionado)
        
        evolucao_dados.append({
            'Mes': mes.strftime('%Y-%m'),
            'Momento_Vida': momento,
            'Score_Momento': score_momento,
            'Saude_Score': saude_score,
            'Saude_Categoria': saude_cat,
            'Risco_Score': risco_score,
            'Risco_Categoria': risco_cat
        })
    
    df_evolucao = pd.DataFrame(evolucao_dados)
    
    # Exibir métricas atuais
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        momento_atual = df_evolucao['Momento_Vida'].iloc[-1]
        st.metric("Momento de Vida", momento_atual)
    
    with col2:
        saude_atual = df_evolucao['Saude_Score'].iloc[-1]
        saude_cat_atual = df_evolucao['Saude_Categoria'].iloc[-1]
        st.metric("Saúde da Empresa", f"{saude_atual:.0f}", delta=f"{saude_cat_atual}")
    
    with col3:
        risco_atual = df_evolucao['Risco_Score'].iloc[-1]
        risco_cat_atual = df_evolucao['Risco_Categoria'].iloc[-1]
        st.metric("Risco Dependência", f"{risco_atual:.0f}", delta=f"{risco_cat_atual}")
    
    with col4:
        # Calcular tendência geral
        if len(df_evolucao) > 1:
            saude_inicial = df_evolucao['Saude_Score'].iloc[0]
            saude_final = df_evolucao['Saude_Score'].iloc[-1]
            tendencia = "📈 Melhorando" if saude_final > saude_inicial else "📉 Piorando" if saude_final < saude_inicial else "➡️ Estável"
        else:
            tendencia = "➡️ Estável"
        st.metric("Tendência Geral", tendencia)
    
    # Gráficos de evolução
    col1, col2 = st.columns(2)
    
    with col1:
        # Gráfico de Saúde da Empresa
        fig_saude = go.Figure()
        
        fig_saude.add_trace(go.Scatter(
            x=df_evolucao['Mes'],
            y=df_evolucao['Saude_Score'],
            mode='lines+markers',
            name='Saúde da Empresa',
            line=dict(color='green', width=3),
            marker=dict(size=8)
        ))
        
        fig_saude.update_layout(
            title="Evolução da Saúde da Empresa",
            xaxis_title="Mês",
            yaxis_title="Score (0-100)",
            height=400
        )
        fig_saude.update_yaxes(range=[0, 100])
        st.plotly_chart(fig_saude, use_container_width=True)
    
    with col2:
        # Gráfico de Risco de Dependência
        fig_risco = go.Figure()
        
        fig_risco.add_trace(go.Scatter(
            x=df_evolucao['Mes'],
            y=df_evolucao['Risco_Score'],
            mode='lines+markers',
            name='Risco de Dependência',
            line=dict(color='red', width=3),
            marker=dict(size=8)
        ))
        
        fig_risco.update_layout(
            title="Evolução do Risco de Dependência",
            xaxis_title="Mês",
            yaxis_title="Score (0-100)",
            height=400
        )
        fig_risco.update_yaxes(range=[0, 100])
        st.plotly_chart(fig_risco, use_container_width=True)
    
    # Explicações detalhadas
    col1, col2 = st.columns(2)
    
    with col1:
        with st.expander("🔍 Como funciona o Momento de Vida", expanded=False):
            st.markdown("""
            **Classificação:**
            - 🌱 **Iniciante**: ≤ 2 meses de dados
            - 📈 **Desenvolvimento**: Crescimento > 20% + Estabilidade alta (CV < 0.3)
            - 🏢 **Madura**: Crescimento positivo + Estabilidade moderada (CV < 0.5)
            - 📉 **Declínio**: Crescimento < -10%
            
            **Para o Santander:** Empresas em desenvolvimento são ideais para crédito de crescimento. 
            Empresas maduras são estáveis para produtos tradicionais.
            """)
    
    with col2:
        with st.expander("🔍 Como funciona a Saúde da Empresa", expanded=False):
            st.markdown("""
            **Cálculo (0-100):**
            - **Crescimento (30%)**: Variação do saldo desde o início
            - **Estabilidade (25%)**: Coeficiente de variação do saldo
            - **Posição (25%)**: Saldo atual vs faturamento
            - **Tendência (20%)**: % de meses com crescimento
            
            **Classificação:**
            - 🟢 **Alta**: ≥ 80 pontos
            - 🟡 **Média**: 60-79 pontos  
            - 🔴 **Baixa**: < 60 pontos
            """)
    
    # Explicação do Risco de Dependência
    with st.expander("🔍 Como funciona o Risco de Dependência", expanded=False):
        st.markdown("""
        **Cálculo (0-100, onde 100 = alto risco):**
        - **Concentração (50%)**: HHI médio de pagamentos e recebimentos
        - **Diversificação (30%)**: Número de parceiros comerciais
        - **Volume (20%)**: Volume total de transações
        
        **Classificação:**
        - 🟢 **Baixo**: < 40 pontos (bem diversificado)
        - 🟡 **Médio**: 40-69 pontos (concentração moderada)
        - 🔴 **Alto**: ≥ 70 pontos (alta dependência)
        
        **Para o Santander:** Risco baixo = cliente diversificado e estável. 
        Risco alto = cliente dependente de poucos parceiros.
        """)
    
    # Score de Cliente Santander (SCS)
    st.subheader("🏆 Score de Cliente Santander (SCS)")
    
    # Dropdown informativo para SCS
    with st.expander("ℹ️ Sobre o Score de Cliente Santander", expanded=False):
        st.markdown("""
        **Como funciona o SCS:**
        - 🎯 **Score 0-100**: Avaliação completa da qualidade do cliente
        - 📊 **5 Dimensões**: Liquidez, Relacionamentos, Tendências, Atividade, Risco
        - 🔄 **Evolução**: Score muda mensalmente baseado no desempenho
        - 📈 **Tendência**: Mostra se cliente está melhorando ou piorando
        
        **Para o Santander:** Score alto = cliente premium para produtos especiais. 
        Score baixo = cliente que precisa de acompanhamento ou produtos básicos.
        """)
    
    # Calcular score
    score_total, detalhamento = calcular_score_santander(df_infos, df_transacoes, cnpj_selecionado)
    
    # Exibir score principal
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        # Gauge chart para o score
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = score_total,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Score de Cliente Santander"},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgray"},
                    {'range': [30, 60], 'color': "yellow"},
                    {'range': [60, 100], 'color': "green"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    

if __name__ == "__main__":
    main()
