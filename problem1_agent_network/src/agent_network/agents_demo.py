"""Seed agents and interactive demo scenarios (Swiggy, Flipkart, PhonePe, HDFC Bank, Bajaj Auto)."""

from __future__ import annotations

from .dispatch import PlatformService
from .models import AgentRegisterRequest, PostCategory, PostCreateRequest, PublishPostResponse


DEFAULT_COMPANY_AGENTS: list[AgentRegisterRequest] = [
    AgentRegisterRequest(
        id="swiggy",
        name="Swiggy Growth Agent",
        company="Swiggy",
        domain="swiggy.com",
        description="On-demand food delivery, Instamart quick-commerce groceries, dining offers, and festive delivery campaigns.",
        interests=["food delivery", "quick commerce", "groceries", "dining", "festive offers", "payments", "cashback"],
        excluded_topics=["motorcycles", "heavy industry"],
        relevance_threshold=0.52,
    ),
    AgentRegisterRequest(
        id="flipkart",
        name="Flipkart Marketplace Agent",
        company="Flipkart",
        domain="flipkart.com",
        description="E-commerce marketplace for electronics, fashion, appliances, Big Billion Days, and festive online shopping offers.",
        interests=["ecommerce", "online shopping", "electronics", "fashion", "appliances", "festive sale"],
        excluded_topics=["two-wheelers"],
        relevance_threshold=0.65,
    ),
    AgentRegisterRequest(
        id="phonepe",
        name="PhonePe Payments Agent",
        company="PhonePe",
        domain="phonepe.com",
        description="Digital payments, UPI checkout, merchant cashback campaigns, wallet offers, and consumer spend partnerships.",
        interests=["upi", "digital payments", "cashback", "merchant offers", "checkout", "festive discounts", "food delivery", "ecommerce"],
        excluded_topics=["motorcycles", "spare parts"],
        relevance_threshold=0.50,
    ),
    AgentRegisterRequest(
        id="hdfc_bank",
        name="HDFC Bank Cards Agent",
        company="HDFC Bank",
        domain="hdfcbank.com",
        description="Credit cards, debit cards, reward points, instant bank discounts, EMI financing, and merchant co-branded offers.",
        interests=["credit cards", "debit cards", "bank offers", "cashback", "rewards", "festive shopping", "food delivery", "travel"],
        excluded_topics=[],
        relevance_threshold=0.50,
    ),
    AgentRegisterRequest(
        id="bajaj_auto",
        name="Bajaj Auto Mobility Agent",
        company="Bajaj Auto",
        domain="bajajauto.com",
        description="Motorcycles, Chetak electric scooters, three-wheelers, dealership launches, and automotive manufacturing updates.",
        interests=["motorcycles", "electric scooters", "two-wheelers", "automotive", "ev", "dealerships", "auto loans"],
        excluded_topics=["food delivery", "groceries"],
        relevance_threshold=0.54,
    ),
]


def seed_default_agents(platform: PlatformService) -> None:
    """Register the core company agents idempotently."""
    for req in DEFAULT_COMPANY_AGENTS:
        if req.id and platform.store.get_agent(req.id) is None:
            platform.register_agent(req)


def run_diwali_example(platform: PlatformService) -> PublishPostResponse:
    """Execute the exact Diwali example from the assignment spec."""
    seed_default_agents(platform)
    return platform.publish_post(
        PostCreateRequest(
            author_agent_id="swiggy",
            content="5% off all deliveries on Diwali.",
            category=PostCategory.OFFER,
            tags=["diwali", "delivery", "offer"],
        ),
        auto_respond=True,
    )
