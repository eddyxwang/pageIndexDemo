"""PageIndex Vectorless RAG Demo — Streamlit App.

Demonstrates PageIndex's reasoning-based retrieval approach:
- Tab 1: Document Explorer — browse the hierarchical structure
- Tab 2: Reasoning RAG — watch the LLM navigate the document tree iteratively
- Tab 3: Comparison — side-by-side: reasoning-based vs naive chunking
"""
import streamlit as st
from core.loader import load_document, FlatNode
from core.tree_index import TreeIndex
from core.retriever import ReasoningRetriever
from core.llm import naive_chunk_document, naive_retrieve_chunks, naive_rag_answer

st.set_page_config(page_title="PageIndex Vectorless RAG Demo", layout="wide")

DEMO_QUESTIONS = {
    "Basel MAR21": [
        "What are the seven risk classes in the sensitivities-based method?",
        "How is curvature risk calculated?",
        "What instruments are subject to vega risk capital requirements?",
    ],
    "HSBC Interim Report 2025": [
        "What was HSBC's return on tangible equity in 1H25?",
        "What is HSBC's CET1 capital ratio and dividend policy?",
        "How did HSBC's wealth business perform in 1H25?",
    ],
}


# ── Cached data loading ────────────────────────────────────────────
@st.cache_resource
def load_doc_data(doc_name: str):
    nodes = load_document(doc_name)
    tree = TreeIndex(nodes)
    retriever = ReasoningRetriever(nodes, tree, doc_name)
    return nodes, tree, retriever


# ── Sidebar ─────────────────────────────────────────────────────────
st.sidebar.title("📄 PageIndex Demo")
st.sidebar.markdown("**Vectorless Reasoning-based RAG**")
st.sidebar.markdown("---")
doc_choice = st.sidebar.selectbox("Select Document", list(DEMO_QUESTIONS.keys()))
st.sidebar.markdown("---")
st.sidebar.markdown("### Quick Questions")
selected_q = None
for q in DEMO_QUESTIONS[doc_choice]:
    if st.sidebar.button(q, key=f"q_{q}"):
        selected_q = q

st.sidebar.markdown("---")
st.sidebar.markdown(
    "💡 **How it works:** Instead of embedding + vector search, "
    "the LLM reads the document's Table of Contents (summaries), "
    "selects the most relevant section, extracts information, "
    "and repeats until it has enough to answer."
)

# ── Load data ───────────────────────────────────────────────────────
nodes, tree, retriever = load_doc_data(doc_choice)

# ── Tabs ────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "📂 Document Explorer",
    "🧠 Reasoning RAG",
    "⚖️ vs Naive Chunking",
])


# ═══════════════════════════════════════════════════════════════════
# Tab 1: Document Explorer
# ═══════════════════════════════════════════════════════════════════
with tab1:
    st.header("Document Structure (PageIndex Output)")
    st.caption(
        f"**{doc_choice}** — {len(nodes)} nodes · "
        f"This hierarchical tree IS the index. No vectors needed."
    )

    for node in nodes:
        indent = "　" * node.depth
        pages = f"p.{node.start_index}–{node.end_index}"
        icon = "📁" if node.children_ids else "📄"
        label = f"{indent}{icon} **{node.title}** ({pages})"

        with st.expander(label, expanded=False):
            breadcrumb = " > ".join(tree.get_breadcrumb(node.node_id))
            st.caption(f"🗂️ {breadcrumb}")
            st.markdown("**Summary (used as ToC for LLM navigation):**")
            st.info(node.summary[:600] + ("..." if len(node.summary) > 600 else ""))
            if st.checkbox("Show full text", key=f"txt_{node.node_id}"):
                st.markdown(node.text[:5000])


# ═══════════════════════════════════════════════════════════════════
# Tab 2: Reasoning RAG
# ═══════════════════════════════════════════════════════════════════
with tab2:
    st.header("🧠 Reasoning-based RAG (PageIndex Approach)")
    st.markdown(
        "The LLM iteratively navigates the document tree: "
        "**Read ToC → Select Section → Extract Info → Sufficient? → Answer**"
    )

    query = st.text_input(
        "Ask a question:",
        value=selected_q or "",
        key="reasoning_input",
    )

    max_steps = st.slider("Max navigation steps", 2, 8, 5, key="max_steps")

    if query:
        # Show the reasoning trace in real-time
        status = st.status("🔍 Navigating document...", expanded=True)

        with status:
            result = retriever.retrieve_and_answer(query, max_iterations=max_steps)

            for step in result.steps:
                if step.action == "select_section":
                    st.markdown(
                        f"**Step {step.step_num}: Navigate to** `{step.node_title}` "
                        f"({step.pages})"
                    )
                    st.caption(f"Path: {step.breadcrumb}")
                    st.caption(f"💭 Reasoning: {step.reasoning}")
                    with st.expander("📋 Extracted information", expanded=False):
                        st.markdown(step.extracted_info)
                elif step.action == "answer":
                    st.markdown(f"**Step {step.step_num}: Ready to answer**")
                    st.caption(f"💭 {step.reasoning}")

            status.update(
                label=f"✅ Done — visited {len(result.sections_visited)} sections in {result.total_steps} steps",
                state="complete",
            )

        # Final answer
        st.markdown("---")
        st.markdown("### Answer")
        st.markdown(result.answer)

        # Navigation summary
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Sections Visited", len(result.sections_visited))
        with col2:
            st.metric("Total Steps", result.total_steps)

        st.caption(
            f"Visited: {' → '.join(result.sections_visited)} "
            f"(out of {len(nodes)} total nodes)"
        )


# ═══════════════════════════════════════════════════════════════════
# Tab 3: Comparison — Reasoning vs Naive
# ═══════════════════════════════════════════════════════════════════
with tab3:
    st.header("⚖️ Reasoning RAG vs Naive Chunking")
    st.markdown(
        "**Left:** PageIndex vectorless reasoning — navigates the document structure.\n\n"
        "**Right:** Traditional approach — fixed-size chunks, no structure awareness."
    )

    cmp_query = st.text_input(
        "Ask a question to compare:",
        value=selected_q or "",
        key="cmp_input",
    )

    if cmp_query:
        col_left, col_right = st.columns(2)

        # Left: Reasoning RAG
        with col_left:
            st.subheader("🧠 Reasoning RAG")
            with st.spinner("Navigating document tree..."):
                r_result = retriever.retrieve_and_answer(cmp_query, max_iterations=5)

            st.markdown(r_result.answer)

            st.markdown("---")
            st.caption("**Navigation trace:**")
            for step in r_result.steps:
                if step.action == "select_section":
                    st.caption(
                        f"→ {step.node_title} ({step.pages})"
                    )

            st.success(
                f"Visited {len(r_result.sections_visited)}/{len(nodes)} sections · "
                f"Preserved document structure · Page citations included"
            )

        # Right: Naive Chunking
        with col_right:
            st.subheader("📦 Naive Chunking")
            with st.spinner("Chunking and retrieving..."):
                chunks = naive_chunk_document(nodes, chunk_size=500, overlap=50)
                selected = naive_retrieve_chunks(cmp_query, chunks, top_k=5)
                selected_texts = [text for _, text in selected]
                n_answer = naive_rag_answer(cmp_query, selected_texts)

            st.markdown(n_answer)

            st.markdown("---")
            st.caption("**Retrieved chunks:**")
            for idx, text in selected:
                st.caption(f"→ Chunk #{idx}: {text[:80]}...")

            st.warning(
                f"Retrieved {len(selected)}/{len(chunks)} chunks · "
                f"No structure · No page references · Fixed 500-char splits"
            )
