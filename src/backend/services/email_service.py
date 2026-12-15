"""
services/email_service.py — Branded HTML SMTP & Development Email Delivery Service
==================================================================================
Sends multipart HTML + plain-text emails for account verification, password recovery,
username reminders, locked/suspicious recovery, and security alerts via configurable
environment SMTP settings. Never hardcodes credentials and never exposes production
tokens or usernames in unauthenticated HTTP responses.
"""

from __future__ import annotations

import html
import smtplib
from email.message import EmailMessage
from typing import Optional
from urllib.parse import quote

from fastapi import HTTPException

from src.backend.core.config import settings
from src.backend.core.logging_config import logger
from src.backend.schemas.auth import DevelopmentPreviewNotice


def _render_branded_html(
    title: str,
    greeting: str,
    intro: str,
    cta_label: Optional[str] = None,
    cta_url: Optional[str] = None,
    highlight_box: Optional[str] = None,
    expiration_note: Optional[str] = None,
    security_warning: Optional[str] = None,
) -> str:
    safe_title = html.escape(title)
    safe_greeting = html.escape(greeting)
    safe_intro = html.escape(intro)
    safe_exp = html.escape(expiration_note) if expiration_note else ""
    safe_warn = (
        html.escape(security_warning)
        if security_warning
        else "If you did not request this action, do not click the link and review your account security immediately."
    )

    cta_html = ""
    if cta_label and cta_url:
        safe_label = html.escape(cta_label)
        safe_url = html.escape(cta_url, quote=True)
        cta_html = f"""
        <div style="margin:24px 0;">
          <a href="{safe_url}"
             style="display:inline-block;background-color:#00BFA5;color:#071321;font-weight:700;
                    text-decoration:none;padding:12px 24px;border-radius:4px;font-size:14px;">
            {safe_label}
          </a>
        </div>
        <p style="font-size:12px;color:#8FA3B8;word-break:break-all;">
          Or copy this link into your browser:<br />
          <span style="color:#22B8CF;">{safe_url}</span>
        </p>
        """

    highlight_html = ""
    if highlight_box:
        highlight_html = f"""
        <div style="margin:18px 0;padding:14px 16px;background-color:#071321;border:1px solid #243C52;
                    border-radius:4px;color:#EAF0F5;font-family:monospace;font-size:14px;">
          {html.escape(highlight_box)}
        </div>
        """

    exp_html = (
        f'<p style="font-size:12px;color:#22B8CF;margin:14px 0 0 0;">{safe_exp}</p>'
        if safe_exp
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /></head>
<body style="margin:0;padding:24px;background-color:#071321;font-family:Arial,Helvetica,sans-serif;color:#EAF0F5;">
  <div style="max-width:560px;margin:0 auto;background-color:#102438;border:1px solid #243C52;border-radius:6px;overflow:hidden;">
    <div style="background-color:#0B1B2B;padding:20px 24px;border-bottom:1px solid #243C52;">
      <div style="font-size:11px;letter-spacing:1.4px;text-transform:uppercase;color:#00BFA5;font-weight:700;">
        UPI Fraud Intelligence
      </div>
      <h1 style="margin:6px 0 0 0;font-size:18px;color:#EAF0F5;">{safe_title}</h1>
    </div>
    <div style="padding:24px;font-size:14px;line-height:1.6;color:#EAF0F5;">
      <p style="margin-top:0;">{safe_greeting}</p>
      <p style="color:#C7D6E4;">{safe_intro}</p>
      {highlight_html}
      {cta_html}
      {exp_html}
      <div style="margin-top:22px;padding:12px 14px;background-color:#142B40;border-left:3px solid #F0A44B;font-size:12px;color:#C7D6E4;">
        <strong style="color:#F0A44B;">Security Notice:</strong> {safe_warn}
      </div>
    </div>
    <div style="padding:14px 24px;background-color:#0B1B2B;border-top:1px solid #243C52;font-size:11px;color:#8FA3B8;">
      UPI Fraud Intelligence · Account Security &amp; Recovery Service
    </div>
  </div>
</body>
</html>"""


class EmailDeliveryService:
    """Delivers transactional security and recovery emails via SMTP or strict dev preview."""

    @property
    def is_smtp_configured(self) -> bool:
        return bool(settings.SMTP_HOST.strip() and settings.SMTP_FROM_EMAIL.strip())

    def _send_smtp(self, to_email: str, subject: str, body_text: str, body_html: str) -> None:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = settings.SMTP_FROM_EMAIL
        msg["To"] = to_email
        msg.set_content(body_text)
        msg.add_alternative(body_html, subtype="html")

        try:
            with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=15) as server:
                if settings.SMTP_USE_TLS:
                    server.starttls()
                if settings.SMTP_USER and settings.SMTP_PASSWORD:
                    server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
                server.send_message(msg)
            domain = to_email.split("@")[-1] if "@" in to_email else "recipient"
            logger.info(f"Transactional auth email dispatched via SMTP to domain '{domain}'.")
        except Exception as exc:
            logger.error(f"SMTP delivery failed for '{subject}': {type(exc).__name__}")
            raise HTTPException(
                status_code=503,
                detail="Unable to deliver email right now. Please try again shortly.",
            ) from exc

    def _check_production_smtp(self, context_label: str) -> None:
        if settings.APP_ENV == "production" and not self.is_smtp_configured:
            logger.error(f"SMTP is not configured in production environment for {context_label}.")
            raise HTTPException(
                status_code=503,
                detail="Email delivery service is not configured.",
            )

    def send_verification_email(
        self, to_email: str, full_name: str, raw_token: str
    ) -> Optional[DevelopmentPreviewNotice]:
        base = settings.FRONTEND_BASE_URL.rstrip("/")
        verify_url = f"{base}/verify-email?token={quote(raw_token, safe='')}"

        if self.is_smtp_configured:
            body_text = (
                f"Hello {full_name},\n\n"
                "Please verify your email address for UPI Fraud Intelligence by opening this link:\n"
                f"{verify_url}\n\n"
                f"This link expires in {settings.EMAIL_VERIFICATION_EXPIRE_HOURS} hours.\n"
                "If you did not create this account, you can safely ignore this message.\n"
            )
            body_html = _render_branded_html(
                title="Verify Your Email Address",
                greeting=f"Hello {full_name},",
                intro="Confirm your email address to activate verified account recovery for UPI Fraud Intelligence.",
                cta_label="Verify Email Address",
                cta_url=verify_url,
                expiration_note=f"This link is single-use and expires in {settings.EMAIL_VERIFICATION_EXPIRE_HOURS} hours.",
                security_warning="If you did not register this account, you can safely ignore this message.",
            )
            self._send_smtp(to_email, "Verify your UPI Fraud Intelligence email", body_text, body_html)
            return None

        self._check_production_smtp("email verification")
        return DevelopmentPreviewNotice(
            message=(
                "SMTP is not configured (Development Mode Only). "
                "Use the link or token below to complete email verification."
            ),
            verification_token=raw_token,
            verification_url=verify_url,
        )

    def send_password_reset_email(
        self, to_email: str, full_name: str, raw_token: str
    ) -> Optional[DevelopmentPreviewNotice]:
        base = settings.FRONTEND_BASE_URL.rstrip("/")
        reset_url = f"{base}/reset-password?token={quote(raw_token, safe='')}"

        if self.is_smtp_configured:
            body_text = (
                f"Hello {full_name},\n\n"
                "We received a request to reset your UPI Fraud Intelligence password.\n"
                f"Reset your password here: {reset_url}\n\n"
                f"This link is single-use and expires in {settings.PASSWORD_RESET_EXPIRE_MINUTES} minutes.\n"
                "If you did not request a password reset, please secure your account immediately.\n"
            )
            body_html = _render_branded_html(
                title="Password Reset Request",
                greeting=f"Hello {full_name},",
                intro="We received a request to reset your password for your UPI Fraud Intelligence account.",
                cta_label="Reset Password",
                cta_url=reset_url,
                expiration_note=f"This reset link is single-use and expires in {settings.PASSWORD_RESET_EXPIRE_MINUTES} minutes.",
                security_warning=(
                    "If you did not request a password reset, ignore this email and consider locking active sessions via Account Recovery."
                ),
            )
            self._send_smtp(to_email, "Reset your UPI Fraud Intelligence password", body_text, body_html)
            return None

        self._check_production_smtp("password recovery")
        return DevelopmentPreviewNotice(
            message=(
                "SMTP is not configured (Development Mode Only). "
                "Use the link or token below to complete password reset."
            ),
            reset_token=raw_token,
            reset_url=reset_url,
        )

    def send_username_recovery_email(
        self, to_email: str, full_name: str, username: str
    ) -> Optional[DevelopmentPreviewNotice]:
        if self.is_smtp_configured:
            body_text = (
                f"Hello {full_name},\n\n"
                f"Your UPI Fraud Intelligence username is: {username}\n\n"
                "If you did not request this username reminder, please review your account security.\n"
            )
            body_html = _render_branded_html(
                title="Username Recovery",
                greeting=f"Hello {full_name},",
                intro="You requested a reminder of your UPI Fraud Intelligence sign-in username.",
                highlight_box=f"Username: {username}",
                security_warning="If you did not request this username reminder, check your recent account activity.",
            )
            self._send_smtp(to_email, "Your UPI Fraud Intelligence username", body_text, body_html)
            return None

        self._check_production_smtp("username recovery")
        # Never leak username in unauthenticated API response
        return DevelopmentPreviewNotice(
            message=(
                "SMTP is not configured (Development Mode Only). "
                "Username email delivery was simulated without exposing account usernames in the API response."
            ),
        )

    def send_account_recovery_email(
        self, to_email: str, full_name: str, purpose: str, raw_token: str
    ) -> Optional[DevelopmentPreviewNotice]:
        base = settings.FRONTEND_BASE_URL.rstrip("/")
        mode = "locked" if purpose == "LOCKED_UNLOCK" else "suspicious"
        rec_url = f"{base}/account-recovery?mode={mode}&token={quote(raw_token, safe='')}"
        title = (
            "Unlock Temporarily Locked Account"
            if purpose == "LOCKED_UNLOCK"
            else "Suspicious Access — Revoke Active Sessions"
        )
        cta_label = (
            "Verify Ownership & Unlock Account"
            if purpose == "LOCKED_UNLOCK"
            else "Confirm & Revoke Active Sessions"
        )
        intro = (
            "Verify your email ownership to unlock your temporarily locked UPI Fraud Intelligence account."
            if purpose == "LOCKED_UNLOCK"
            else "Confirm below to revoke all active sessions and require a fresh password reset for your account."
        )

        if self.is_smtp_configured:
            body_text = (
                f"Hello {full_name},\n\n{intro}\n\nOpen: {rec_url}\n\n"
                f"This link is single-use and expires in {settings.ACCOUNT_RECOVERY_TOKEN_EXPIRE_MINUTES} minutes.\n"
            )
            body_html = _render_branded_html(
                title=title,
                greeting=f"Hello {full_name},",
                intro=intro,
                cta_label=cta_label,
                cta_url=rec_url,
                expiration_note=(
                    f"This recovery token is single-use and expires in {settings.ACCOUNT_RECOVERY_TOKEN_EXPIRE_MINUTES} minutes."
                ),
            )
            self._send_smtp(to_email, f"UPI Fraud Intelligence — {title}", body_text, body_html)
            return None

        self._check_production_smtp("account recovery")
        return DevelopmentPreviewNotice(
            message=(
                "SMTP is not configured (Development Mode Only). "
                "Use the link or token below to complete ownership verification."
            ),
            recovery_token=raw_token,
            recovery_url=rec_url,
        )

    def send_security_notification_email(
        self,
        to_email: str,
        full_name: str,
        subject: str,
        headline: str,
        message_body: str,
    ) -> None:
        if not self.is_smtp_configured:
            return
        body_text = (
            f"Hello {full_name},\n\n{message_body}\n\n"
            "If you did not perform or authorize this change, contact an administrator immediately.\n"
        )
        body_html = _render_branded_html(
            title=headline,
            greeting=f"Hello {full_name},",
            intro=message_body,
            security_warning="If you did not perform or authorize this change, contact your administrator immediately.",
        )
        try:
            self._send_smtp(to_email, f"UPI Fraud Intelligence — {subject}", body_text, body_html)
        except HTTPException:
            logger.warning(f"Best-effort security alert email failed for '{subject}'.")


email_delivery_service = EmailDeliveryService()
