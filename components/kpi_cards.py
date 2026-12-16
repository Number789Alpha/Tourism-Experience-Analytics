"""
Reusable KPI card and page hero header components.
"""

from __future__ import annotations

from html import escape
from typing import Dict, List, Optional

import streamlit as st


def render_page_header(
    title: str,
    subtitle: str,
    badge: Optional[str] = None,
    about: Optional[str] = None,
) -> None:
    badge_html = f'<span class="t360-badge t360-badge-info" style="margin-bottom:0.4rem;">{escape(badge)}</span><br/>' if badge else ""
    st.markdown(
        f"""
        <div class="t360-hero">
            {badge_html}
            <h1>{escape(title)}</h1>
            <p>{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if about:
        st.markdown(
            f"""
            <div class="t360-about-page">
                <span>About This Page</span>{escape(about)}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpi_grid(cards: List[Dict[str, str]], cols_per_row: int = 4) -> None:
    """
    Render responsive rows of enterprise KPI cards.
    Each card dict supports: label, value, sub (optional), tone ('ok'|'warn'|'bad'|'info', optional), help (optional).
    """
    for start in range(0, len(cards), cols_per_row):
        row_cards = cards[start : start + cols_per_row]
        cols = st.columns(len(row_cards))
        for col, card in zip(cols, row_cards):
            with col:
                tone = card.get("tone")
                sub = card.get("sub", "")
                if tone and sub:
                    sub_html = f'<div class="t360-kpi-sub"><span class="t360-badge t360-badge-{escape(tone)}">{escape(sub)}</span></div>'
                elif sub:
                    sub_html = f'<div class="t360-kpi-sub">{escape(sub)}</div>'
                else:
                    sub_html = ""
                tooltip = f' title="{escape(card["help"])}"' if card.get("help") else ""
                st.markdown(
                    f"""
                    <div class="t360-kpi"{tooltip}>
                        <div class="t360-kpi-label">{escape(card["label"])}</div>
                        <div class="t360-kpi-value">{escape(str(card["value"]))}</div>
                        {sub_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        if start + cols_per_row < len(cards):
            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
