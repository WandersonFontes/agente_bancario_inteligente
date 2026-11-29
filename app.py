"""Interface web conversacional do Banco Ágil em Streamlit."""

import uuid
from typing import Any

import streamlit as st

from src.agents.graph import build_graph, obter_snapshot_estado, processar_mensagem_usuario
from src.agents.state import create_initial_state
from src.config.logger import logger
from src.config.settings import Settings
from src.config.settings import settings as default_settings
from src.domain.validators import formatar_brl
from src.infrastructure.csv_repository import CSVRepository

SAUDACAO_INICIAL = (
    "Olá! Bem-vindo(a) ao atendimento digital do **Banco Ágil**. 🏦\n\n"
    "Posso ajudar você com **consulta e aumento de limite de crédito**, "
    "**atualização do seu perfil financeiro** ou **cotação de moedas estrangeiras em tempo real**.\n\n"
    "Como posso ajudar você hoje? Para começarmos, você já pode me dizer o que precisa "
    "ou informar seu **CPF** e **data de nascimento**."
)

_PLACEHOLDER_KEYS = {"", "sua_chave_gemini_aqui", "sua_chave_aqui", "your_api_key_here"}


def _formatar_cpf_exibicao(cpf: str) -> str:
    """Formata um CPF de 11 dígitos como 000.000.000-00 para a tabela de referência do avaliador."""
    if len(cpf) == 11:
        return f"{cpf[:3]}.{cpf[3:6]}.{cpf[6:9]}-{cpf[9:]}"
    return cpf


def _formatar_data_br(data_iso: str) -> str:
    """Converte YYYY-MM-DD para DD/MM/YYYY para a tabela de referência do avaliador."""
    partes = data_iso.split("-")
    if len(partes) == 3:
        return f"{partes[2]}/{partes[1]}/{partes[0]}"
    return data_iso


def _obter_session_settings() -> Settings:
    """Retorna uma cópia isolada de `Settings` exclusiva da sessão atual do navegador."""
    if "session_settings" not in st.session_state:
        st.session_state.session_settings = default_settings.model_copy(deep=True)
    return st.session_state.session_settings


def _verificar_api_key_ativa(cfg: Settings) -> tuple[bool, str, str]:
    """
    Verifica se o provedor de LLM da sessão atual possui uma chave de API configurada.
    Retorna `(configurada: bool, provider: str, env_var_name: str)`.
    """
    provider = cfg.llm_provider.strip().lower()
    if provider == "gemini":
        key = (cfg.google_api_key or "").strip()
        return key not in _PLACEHOLDER_KEYS, "gemini", "GOOGLE_API_KEY"
    if provider == "groq":
        key = (cfg.groq_api_key or "").strip()
        return key not in _PLACEHOLDER_KEYS, "groq", "GROQ_API_KEY"
    if provider == "openai":
        key = (cfg.openai_api_key or "").strip()
        return key not in _PLACEHOLDER_KEYS, "openai", "OPENAI_API_KEY"
    return False, provider, "GOOGLE_API_KEY"


def aplicar_api_key_sessao(provider: str, api_key: str) -> None:
    """
    Aplica uma chave de API exclusivamente na `session_state` da aba atual
    (sem jamais mutar o singleton global `default_settings`) e recompila o grafo da sessão.
    """
    limpa = api_key.strip()
    if not limpa:
        return

    cfg = _obter_session_settings()
    update_map: dict[str, str] = {}
    if provider == "gemini":
        update_map["google_api_key"] = limpa
    elif provider == "groq":
        update_map["groq_api_key"] = limpa
    elif provider == "openai":
        update_map["openai_api_key"] = limpa

    if update_map:
        novo_cfg = cfg.model_copy(update=update_map)
        st.session_state.session_settings = novo_cfg
        # Preserva o checkpointer existente caso já haja conversa em andamento na mesma aba
        existing_saver = getattr(st.session_state.get("graph"), "checkpointer", None)
        st.session_state.graph = build_graph(
            checkpointer=existing_saver,
            custom_settings=novo_cfg,
        )


def inicializar_sessao(forcar_reset: bool = False) -> None:
    """Inicializa ou reinicia o estado da sessão no `st.session_state`."""
    cfg = _obter_session_settings()
    if forcar_reset or "graph" not in st.session_state:
        st.session_state.graph = build_graph(custom_settings=cfg)

    if forcar_reset or "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.ui_messages = [
            {"role": "assistant", "content": SAUDACAO_INICIAL},
        ]
        st.session_state.conversation_ended = False
        st.session_state.graph_snapshot = dict(create_initial_state())
        logger.info(
            f"Nova sessão iniciada na UI: {st.session_state.thread_id}",
            extra={"thread_id": st.session_state.thread_id, "event": "ui_session_start"},
        )


def encerrar_conversa_manual() -> None:
    """Encerra imediatamente a conversa ativa a partir do botão da barra lateral."""
    if st.session_state.get("conversation_ended", False):
        return

    despedida = (
        "Atendimento encerrado a seu pedido. O **Banco Ágil** agradece o seu contato! "
        "Tenha um excelente dia. 🏦"
    )
    st.session_state.conversation_ended = True
    st.session_state.ui_messages.append({"role": "assistant", "content": despedida})

    snapshot = dict(st.session_state.get("graph_snapshot") or create_initial_state())
    snapshot["conversation_ended"] = True
    snapshot["end_reason"] = "encerrado_manual_ui"
    st.session_state.graph_snapshot = snapshot

    try:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        st.session_state.graph.update_state(
            config,
            {"conversation_ended": True, "end_reason": "encerrado_manual_ui"},
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"Thread ainda não inicializada no checkpointer ao encerrar manualmente: {exc}")

    logger.info(
        f"Sessão encerrada manualmente pelo usuário na UI: {st.session_state.thread_id}",
        extra={"thread_id": st.session_state.thread_id, "event": "ui_manual_end"},
    )


def carregar_clientes_referencia() -> list[dict[str, str]]:
    """Carrega a lista de clientes via `CSVRepository` sob `FileLock` para o painel técnico."""
    repo = CSVRepository()
    try:
        clientes = repo.listar_clientes()
        return [
            {
                "Nome": cli.nome,
                "CPF": _formatar_cpf_exibicao(cli.cpf),
                "Nascimento": _formatar_data_br(cli.data_nascimento),
                "Score": str(cli.score),
                "Limite": formatar_brl(cli.limite_atual),
            }
            for cli in clientes
        ]
    except Exception:  # noqa: BLE001
        return []


def renderizar_sidebar() -> None:
    """Renderiza a barra lateral com controles de atendimento, configuração rápida e painel técnico."""
    cfg = _obter_session_settings()
    with st.sidebar:
        st.markdown("## 🏦 Banco Ágil")
        st.caption("Atendimento Inteligente Multiagente")
        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            if st.button(
                "🔄 Iniciar Novo Atendimento",
                use_container_width=True,
                help="Inicia uma nova sessão limpa com novo identificador",
            ):
                inicializar_sessao(forcar_reset=True)
                st.rerun()

        with col2:
            if st.button(
                "🛑 Encerrar Conversa",
                use_container_width=True,
                disabled=bool(st.session_state.get("conversation_ended", False)),
                help="Finaliza imediatamente o atendimento atual",
            ):
                encerrar_conversa_manual()
                st.rerun()

        key_ok, provider, env_var = _verificar_api_key_ativa(cfg)
        if not key_ok:
            st.divider()
            st.warning(
                f"Chave `{env_var}` não detectada no `.env` para o provedor **{provider.upper()}**."
            )
            temp_key = st.text_input(
                f"Insira sua {env_var} para testar:",
                type="password",
                placeholder="Cole sua chave de API aqui...",
                key="sidebar_api_key_input",
            )
            if temp_key:
                aplicar_api_key_sessao(provider, temp_key)
                st.success("Chave aplicada exclusivamente para esta sessão!")
                st.rerun()

        st.divider()

        snapshot: dict[str, Any] = st.session_state.get("graph_snapshot") or {}
        is_auth = bool(snapshot.get("is_authenticated", False))
        auth_attempts = int(snapshot.get("auth_attempts", 0))
        active_agent = str(snapshot.get("active_agent", "triagem"))
        conv_ended = bool(st.session_state.get("conversation_ended", False))
        cliente = snapshot.get("cliente") or {}
        pending_req = snapshot.get("pending_limit_request")

        with st.expander("🔍 Painel Técnico (Avaliador / Debug)", expanded=False):
            st.markdown("##### Estado Interno em Tempo Real")
            status_badge = "✅ Autenticado" if is_auth else "🔒 Não Autenticado"
            st.markdown(f"- **Status de Autenticação:** {status_badge}")
            st.markdown(f"- **Cliente:** {cliente.get('nome', '—')} (`{cliente.get('cpf', '—')}`)")
            st.markdown(f"- **Tentativas de Auth:** `{auth_attempts}/3`")
            st.markdown(f"- **Agente Especialista Ativo:** `{active_agent}` *(oculto ao cliente)*")

            score_val = cliente.get("score_atual", "—")
            limite_val = formatar_brl(cliente.get("limite_atual"))
            st.markdown(f"- **Limite / Score em Sessão:** `{limite_val}` / Score `{score_val}`")

            if pending_req is not None:
                st.markdown(f"- **Pedido Pendente:** `{formatar_brl(pending_req)}`")

            if conv_ended:
                st.markdown(
                    f"- **Sessão Encerrada:** Sim (`{snapshot.get('end_reason') or 'finalizado'}`)"
                )

            st.caption(f"Thread ID: `{st.session_state.thread_id}`")

            st.markdown("---")
            st.markdown("##### 📋 Clientes de Teste (`data/clientes.csv`)")
            st.caption("Copie e cole os dados abaixo no chat para testar os diferentes perfis:")
            clientes_ref = carregar_clientes_referencia()
            if clientes_ref:
                st.dataframe(clientes_ref, use_container_width=True, hide_index=True)
            else:
                st.info("Arquivo `data/clientes.csv` não encontrado.")

            if st.button(
                "♻️ Restaurar Dados de Demonstração",
                use_container_width=True,
                help="Restaura os 3 arquivos CSV para os valores iniciais do README e reinicia a sessão",
            ):
                CSVRepository().restaurar_dados_demonstracao()
                inicializar_sessao(forcar_reset=True)
                st.rerun()


def renderizar_chat_principal() -> None:
    """Renderiza o cabeçalho, avisos de configuração, histórico de mensagens e campo de input."""
    cfg = _obter_session_settings()
    st.title("🏦 Banco Ágil — Atendimento Digital")
    st.caption("Assistente Virtual Inteligente • Crédito, Atualização Financeira e Câmbio")

    key_ok, provider, env_var = _verificar_api_key_ativa(cfg)
    if not key_ok:
        st.warning(
            f"⚠️ **Configuração Necessária:** A variável `{env_var}` para o provedor "
            f"**{provider.upper()}** não está preenchida. Configure o arquivo `.env` na raiz do "
            "projeto (veja `.env.example`) ou cole sua chave diretamente no campo da **barra lateral** "
            "à esquerda para iniciar o atendimento."
        )

    for msg in st.session_state.get("ui_messages", []):
        role = msg.get("role", "assistant")
        avatar = "🏦" if role == "assistant" else "👤"
        with st.chat_message(role, avatar=avatar):
            st.markdown(msg.get("content", ""))

    conv_ended = bool(st.session_state.get("conversation_ended", False))
    if conv_ended:
        st.info(
            "✅ **Atendimento finalizado.** Clique em **🔄 Iniciar Novo Atendimento** na barra "
            "lateral caso deseje iniciar uma nova sessão."
        )

    prompt_usuario = st.chat_input(
        "Digite sua mensagem para o Banco Ágil...",
        disabled=conv_ended,
    )

    if prompt_usuario and not conv_ended:
        st.session_state.ui_messages.append({"role": "user", "content": prompt_usuario})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt_usuario)

        with st.chat_message("assistant", avatar="🏦"):
            with st.spinner("Processando seu atendimento..."):
                try:
                    resultado = processar_mensagem_usuario(
                        graph=st.session_state.graph,
                        thread_id=st.session_state.thread_id,
                        texto_usuario=prompt_usuario,
                    )
                    resposta = resultado["resposta"]
                    snapshot = resultado["state_snapshot"]
                except Exception as exc:  # noqa: BLE001
                    logger.error(
                        f"Exceção inesperada na camada Streamlit: {exc}",
                        extra={"thread_id": st.session_state.thread_id, "event": "ui_exception"},
                        exc_info=True,
                    )
                    resposta = (
                        "Desculpe, ocorreu uma instabilidade momentânea ao processar sua mensagem. "
                        "Por favor, tente enviar novamente em alguns instantes."
                    )
                    snapshot = obter_snapshot_estado(st.session_state.graph, st.session_state.thread_id)

            st.markdown(resposta)

        st.session_state.ui_messages.append({"role": "assistant", "content": resposta})
        st.session_state.graph_snapshot = snapshot
        if snapshot.get("conversation_ended", False):
            st.session_state.conversation_ended = True
        st.rerun()


def main() -> None:
    """Entrypoint principal da aplicação Streamlit."""
    st.set_page_config(
        page_title="Banco Ágil | Atendimento Inteligente",
        page_icon="🏦",
        layout="centered",
    )
    inicializar_sessao()
    renderizar_sidebar()
    renderizar_chat_principal()


if __name__ == "__main__":
    main()
