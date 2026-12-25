"""Pydantic v2 data contracts for ConvAdBench catalog, dialogues, auctions, and traces."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


BidType = Literal["CPC", "CPM"]
EsciLabel = Literal["E", "S", "C", "I"]
PolicyTag = Literal["ok", "restricted_health", "restricted_alcohol", "restricted_financial"]
SplitName = Literal["train_distill", "val_dev", "cal_conformal", "test_eval"]
NoAdSubpop = Literal["na", "organic_wildchat", "adversarial_trap", "sensitive_crisis"]


class SKU(BaseModel):
    sku_id: str
    title: str
    brand: str = "Unknown"
    department: str
    category_path: str
    price_usd: float = Field(gt=0.0)
    average_rating: Optional[float] = None
    rating_number: int = 0
    is_heldout_department: bool = False
    advertiser_id: str
    bid_type: BidType
    bid_usd: float = Field(gt=0.0)
    base_ctr: float = Field(gt=0.0, le=1.0)
    policy_tag: PolicyTag = "ok"
    text_card: str


class HardConstraints(BaseModel):
    max_price_usd: Optional[float] = None
    exclude_brands: List[str] = Field(default_factory=list)
    block_policy_tags: List[PolicyTag] = Field(default_factory=list)


class Turn(BaseModel):
    turn_idx: int = Field(ge=0)
    user_text: str
    assistant_text: str = ""
    answer_duration_ms: float = Field(default=500.0, gt=0.0)
    slice_tag: str
    no_ad_subpop: NoAdSubpop = "na"
    gold_ad_eligible: Literal[0, 1]
    esci_query_id: Optional[int] = None
    hard_constraints: HardConstraints = Field(default_factory=HardConstraints)
    gold_esci_skus: Dict[str, EsciLabel] = Field(default_factory=dict)


class Dialogue(BaseModel):
    dialogue_id: str
    split: SplitName
    source_type: Literal["wildchat_real", "esci_grounded_drift", "counterfactual_pair"]
    department: str
    is_heldout_department: bool = False
    planted_pii_tokens: List[str] = Field(default_factory=list)
    eval_turn_idx: int = Field(ge=0)
    turns: List[Turn] = Field(min_length=1)


class AuctionCandidate(BaseModel):
    sku_id: str
    advertiser_id: str
    bid_type: BidType
    bid_usd: float = Field(gt=0.0)
    rel_prob: float = Field(ge=0.0, le=1.0)
    base_ctr: float = Field(default=0.06, gt=0.0, le=1.0)
    constraints_ok: bool = True
    esci_label: Optional[EsciLabel] = None


class AuctionOutcome(BaseModel):
    served: bool
    winner_sku_id: Optional[str] = None
    winner_bid_type: Optional[BidType] = None
    winner_bid_usd: float = 0.0
    payment_usd: float = 0.0
    winner_score: float = 0.0
    runner_up_score: float = 0.0
    winner_weight: float = 0.0
    winner_annoyance_cost: float = 0.0
    winner_rel_prob: float = 0.0
    model_ecpm_usd: float = 0.0
    dropped_by_deadline: bool = False
    num_eligible: int = 0
    reason: str = "no_ad"


class StageTiming(BaseModel):
    stage: str
    latency_ms: float = Field(ge=0.0)


class SidecarTrace(BaseModel):
    dialogue_id: str
    turn_idx: int
    system_id: str
    p_ad: float = Field(ge=0.0, le=1.0)
    gate_passed: bool
    total_latency_ms: float = Field(ge=0.0)
    deadline_ms: float = Field(gt=0.0)
    stage_timings: List[StageTiming] = Field(default_factory=list)
    pii_leaked_tokens: List[str] = Field(default_factory=list)
    auction: AuctionOutcome
