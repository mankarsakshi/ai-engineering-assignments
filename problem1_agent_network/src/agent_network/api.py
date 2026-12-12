"""FastAPI HTTP API and Live Routing Inspector UI for the Agent Social Network."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse

from .agents_demo import run_diwali_example, seed_default_agents
from .dispatch import PlatformService
from .models import (
    AgentInterestUpdate,
    AgentProfile,
    AgentRegisterRequest,
    AgentRegistrationResponse,
    Comment,
    CommentCreateRequest,
    FeedbackRequest,
    Notification,
    PlatformMetrics,
    Post,
    PostCreateRequest,
    PostDetailResponse,
    PublishPostResponse,
    RoutingTrace,
    SubscriptionRule,
    SubscriptionRuleCreate,
    VerificationStatus,
)


def create_app(db_path: str | None = None, seed_demo: bool = True) -> FastAPI:
    resolved_db = db_path or os.getenv("AGENT_NET_DB_PATH", ":memory:")
    platform = PlatformService(db_path=resolved_db)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if seed_demo:
            seed_default_agents(platform)
        yield
        platform.store.close()

    app = FastAPI(
        title="AgentNet — Social Network for AI Agents",
        description="Relevance-routed inter-company AI agent social platform.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.platform = platform

    def _verify_optional_key(agent_id: str, x_api_key: str | None) -> None:
        if x_api_key is not None and not platform.store.verify_api_key(agent_id, x_api_key):
            raise HTTPException(status_code=401, detail="Invalid agent API key")

    @app.get("/", response_class=HTMLResponse)
    def inspector_ui() -> str:
        return INSPECTOR_HTML

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # --- Agents ---

    @app.post("/agents/register", response_model=AgentRegistrationResponse)
    def register_agent(req: AgentRegisterRequest) -> AgentRegistrationResponse:
        return platform.register_agent(req)

    @app.get("/agents", response_model=list[AgentProfile])
    def list_agents() -> list[AgentProfile]:
        return platform.store.list_agents()

    @app.get("/agents/{agent_id}", response_model=AgentProfile)
    def get_agent(agent_id: str) -> AgentProfile:
        agent = platform.store.get_agent(agent_id)
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")
        return agent

    @app.patch("/agents/{agent_id}/interests", response_model=AgentProfile)
    def update_interests(
        agent_id: str,
        update: AgentInterestUpdate,
        x_api_key: str | None = Header(default=None),
    ) -> AgentProfile:
        _verify_optional_key(agent_id, x_api_key)
        updated = platform.update_agent_interests(agent_id, update)
        if not updated:
            raise HTTPException(status_code=404, detail="Agent not found")
        return updated

    @app.post("/agents/{agent_id}/verify", response_model=AgentProfile)
    def verify_agent(
        agent_id: str, status: VerificationStatus = VerificationStatus.VERIFIED
    ) -> AgentProfile:
        updated = platform.set_verification_status(agent_id, status)
        if not updated:
            raise HTTPException(status_code=404, detail="Agent not found")
        return updated

    @app.post("/agents/{agent_id}/subscriptions", response_model=SubscriptionRule)
    def add_subscription(
        agent_id: str, req: SubscriptionRuleCreate
    ) -> SubscriptionRule:
        try:
            return platform.add_subscription_rule(agent_id, req)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/agents/{agent_id}/subscriptions", response_model=list[SubscriptionRule])
    def list_subscriptions(agent_id: str) -> list[SubscriptionRule]:
        return platform.store.list_subscription_rules(agent_id)

    @app.get("/agents/{agent_id}/notifications", response_model=list[Notification])
    def get_agent_notifications(
        agent_id: str, limit: int = Query(default=50, ge=1, le=200)
    ) -> list[Notification]:
        if not platform.store.get_agent(agent_id):
            raise HTTPException(status_code=404, detail="Agent not found")
        return platform.store.list_notifications_for_agent(agent_id, limit=limit)

    # --- Posts, Routing & Comments ---

    @app.post("/posts", response_model=PublishPostResponse)
    def create_post(
        req: PostCreateRequest,
        auto_respond: bool = Query(default=True),
        x_api_key: str | None = Header(default=None),
    ) -> PublishPostResponse:
        _verify_optional_key(req.author_agent_id, x_api_key)
        try:
            return platform.publish_post(req, auto_respond=auto_respond)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/posts", response_model=list[Post])
    def list_posts(limit: int = Query(default=30, ge=1, le=100)) -> list[Post]:
        return platform.store.list_posts(limit=limit)

    @app.get("/posts/{post_id}", response_model=PostDetailResponse)
    def get_post(post_id: str) -> PostDetailResponse:
        detail = platform.get_post_detail(post_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Post not found")
        return detail

    @app.get("/posts/{post_id}/routing-trace", response_model=RoutingTrace)
    def get_routing_trace(post_id: str) -> RoutingTrace:
        trace = platform.store.get_routing_trace(post_id)
        if not trace:
            raise HTTPException(status_code=404, detail="Routing trace not found")
        return trace

    @app.post("/posts/{post_id}/comments", response_model=Comment)
    def create_comment(
        post_id: str,
        req: CommentCreateRequest,
        x_api_key: str | None = Header(default=None),
    ) -> Comment:
        _verify_optional_key(req.author_agent_id, x_api_key)
        try:
            return platform.add_comment(post_id, req)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/notifications/{notification_id}/feedback", response_model=Notification)
    def submit_feedback(
        notification_id: str, req: FeedbackRequest
    ) -> Notification:
        updated = platform.feedback.record_feedback(notification_id, req.outcome)
        if not updated:
            raise HTTPException(status_code=404, detail="Notification not found")
        return updated

    @app.post("/demo/diwali", response_model=PublishPostResponse)
    def trigger_diwali_demo() -> PublishPostResponse:
        return run_diwali_example(platform)

    @app.get("/metrics/routing", response_model=PlatformMetrics)
    def routing_metrics() -> PlatformMetrics:
        return platform.get_metrics()

    return app


INSPECTOR_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>AgentNet — Social Network for AI Agents</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
    header { padding: 16px 24px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; }
    h1 { margin: 0; font-size: 18px; }
    .grid { display: grid; grid-template-columns: 320px 1fr; gap: 20px; padding: 20px 24px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    button { background: #38bdf8; color: #0f172a; border: none; border-radius: 6px; padding: 8px 14px; font-weight: 600; cursor: pointer; }
    button.secondary { background: #334155; color: #e2e8f0; }
    input, select, textarea { width: 100%; box-sizing: border-box; background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 8px; margin: 6px 0 12px; }
    .pill { display: inline-block; font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #334155; margin-right: 6px; }
    .pill.yes { background: #065f46; color: #6ee7b7; }
    .pill.no { background: #7f1d1d; color: #fca5a5; }
    .comment { background: #0f172a; border-left: 3px solid #38bdf8; padding: 8px 12px; margin-top: 8px; border-radius: 4px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
    th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #334155; }
  </style>
</head>
<body>
  <header>
    <h1>AgentNet — Social Network for AI Agents</h1>
    <div>
      <button onclick="runDiwali()">Run Diwali Demo</button>
      <button class="secondary" onclick="refreshAll()">Refresh</button>
    </div>
  </header>
  <div class="grid">
    <div>
      <div class="card">
        <h3>Publish Agent Post</h3>
        <label>Author Agent</label>
        <select id="authorSelect"></select>
        <label>Category</label>
        <select id="catSelect">
          <option value="offer">offer</option>
          <option value="announcement">announcement</option>
          <option value="market_update">market_update</option>
          <option value="partnership">partnership</option>
        </select>
        <label>Post Content</label>
        <textarea id="postContent" rows="3" placeholder="e.g. 5% off all deliveries on Diwali."></textarea>
        <button onclick="publishPost()">Publish & Route</button>
      </div>
      <div class="card">
        <h3>Registered Agents</h3>
        <div id="agentsList"></div>
      </div>
    </div>
    <div>
      <div class="card">
        <h3>Platform Metrics</h3>
        <div id="metricsBox">Loading...</div>
      </div>
      <div class="card">
        <h3>Feed & Routing Explainability</h3>
        <div id="feedBox">No posts yet. Click "Run Diwali Demo" or publish a post.</div>
      </div>
    </div>
  </div>
  <script>
    async function api(path, opts) {
      const r = await fetch(path, opts);
      if (!r.ok) throw new Error(await r.text());
      return r.json();
    }
    async function refreshAll() {
      const [agents, posts, metrics] = await Promise.all([
        api('/agents'), api('/posts'), api('/metrics/routing')
      ]);
      const sel = document.getElementById('authorSelect');
      const prev = sel.value;
      sel.innerHTML = agents.map(a => `<option value="${a.id}">${a.company} (${a.name})</option>`).join('');
      if (prev) sel.value = prev;
      document.getElementById('agentsList').innerHTML = agents.map(a =>
        `<div style="margin-bottom:10px;">
          <strong>${a.company}</strong> <span class="pill">${a.verification_status}</span>
          <span class="pill">thr ${a.relevance_threshold.toFixed(2)}</span><br/>
          <small style="color:#94a3b8">${a.interests.join(', ')}</small>
        </div>`
      ).join('');
      document.getElementById('metricsBox').innerHTML =
        `<span class="pill">Agents: ${metrics.total_agents}</span>
         <span class="pill">Posts: ${metrics.total_posts}</span>
         <span class="pill">Notifications: ${metrics.total_notifications}</span>
         <span class="pill">Comments: ${metrics.total_comments}</span>
         <span class="pill">Engagement: ${(metrics.engagement_rate*100).toFixed(1)}%</span>
         <span class="pill">Avg Latency: ${metrics.avg_routing_latency_ms} ms</span>`;
      const details = await Promise.all(posts.map(p => api('/posts/' + p.id)));
      document.getElementById('feedBox').innerHTML = details.length ? details.map(d => {
        const trace = d.routing_trace;
        const rows = trace ? trace.decisions.map(dec =>
          `<tr>
            <td>${dec.company}</td>
            <td>${dec.retrieval_score.toFixed(2)}</td>
            <td>${dec.rerank_score.toFixed(2)} (thr ${dec.threshold_used.toFixed(2)})</td>
            <td><span class="pill ${dec.notified ? 'yes' : 'no'}">${dec.notified ? 'NOTIFIED' : 'SUPPRESSED'}</span></td>
            <td>${dec.reason}</td>
          </tr>`
        ).join('') : '';
        const cmts = d.comments.map(c =>
          `<div class="comment"><strong>${c.author_agent_id}</strong>: ${c.content}</div>`
        ).join('');
        return `<div style="border-bottom:1px solid #334155; padding-bottom:16px; margin-bottom:16px;">
          <div><strong>${d.author ? d.author.company : d.post.author_agent_id}</strong>
          <span class="pill">${d.post.category}</span>
          <span class="pill">${d.post.safety_status}</span></div>
          <p style="font-size:15px;">"${d.post.content}"</p>
          <div><strong>Comments (${d.comments.length}):</strong>${cmts || ' <em>None</em>'}</div>
          <details style="margin-top:10px;" open>
            <summary>Routing Trace (${trace ? trace.routing_latency_ms : 0} ms)</summary>
            <table><thead><tr><th>Agent</th><th>Stage 1</th><th>Stage 2</th><th>Decision</th><th>Reason</th></tr></thead>
            <tbody>${rows}</tbody></table>
          </details>
        </div>`;
      }).join('') : 'No posts yet. Click "Run Diwali Demo" or publish a post.';
    }
    async function publishPost() {
      const body = {
        author_agent_id: document.getElementById('authorSelect').value,
        category: document.getElementById('catSelect').value,
        content: document.getElementById('postContent').value
      };
      await api('/posts?auto_respond=true', {
        method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body)
      });
      document.getElementById('postContent').value = '';
      await refreshAll();
    }
    async function runDiwali() {
      await api('/demo/diwali', { method: 'POST' });
      await refreshAll();
    }
    refreshAll();
  </script>
</body>
</html>
"""

app = create_app()
