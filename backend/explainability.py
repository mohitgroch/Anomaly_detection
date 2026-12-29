import os
import json
import random
from typing import Dict, Any, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Check for GEMINI_API_KEY
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def explain_anomaly_with_gemini(
    log: Dict[str, Any], 
    feature_weights: Dict[str, float], 
    risk_score: float
) -> Dict[str, Any]:
    """
    Calls Google Gemini API (or generates high-fidelity local fallback) to produce
    a human-readable SOC analyst threat explanation.
    """
    entity_id = log.get("entity_id") or log.get("user_id", "usr_unknown")
    entity_type = log.get("entity_type", "user")
    geo = log.get("geo_location") or log.get("geolocation", "Unknown")
    ip = log.get("source_ip") or log.get("ip_address", "0.0.0.0")
    resource = log.get("resource_accessed", "/api/v1/auth")
    fingerprint = log.get("device_fingerprint") or log.get("device_id", "dev_unknown")
    failed_logins = int(log.get("failed_logins_1h", 0))
    time_dev = float(log.get("access_time_deviation", 0.0))
    attack_cat = log.get("attack_category") or log.get("anomaly_type", "suspicious_activity")

    prompt = f"""
You are an expert Security Operations Center (SOC) Lead Analyst evaluating a real-time behavioral anomaly.

EVALUATION PAYLOAD:
- Entity ID: {entity_id} (Type: {entity_type})
- Attack Classification: {attack_cat}
- Anomaly Risk Score: {risk_score}/100
- Origin IP / Location: {ip} ({geo})
- Resource Accessed: {resource}
- Device Fingerprint: {fingerprint}
- Failed Logins (Last 1h): {failed_logins}
- Access Time Deviation: {time_dev} std dev
- Feature Weights: {json.dumps(feature_weights)}

Provide a structured JSON response with:
1. "threat_title": Short technical title for the incident.
2. "attack_category": Standard category (Brute Force, Impossible Travel, Credential Stuffing, Lateral Movement, Device Spoofing, Low-and-Slow Exfiltration, Insider Drift).
3. "threat_description": 2-3 sentence technical synthesis of what occurred and why it was flagged.
4. "mitigation_steps": List of 3 actionable SOC remediation steps.

Respond ONLY with raw valid JSON, no markdown codeblocks.
"""

    if GEMINI_API_KEY:
        try:
            from google import genai
            client = genai.Client(api_key=GEMINI_API_KEY)
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            raw_text = response.text.strip()
            if raw_text.startswith("```json"):
                raw_text = raw_text[7:]
            if raw_text.endswith("```"):
                raw_text = raw_text[:-3]
            parsed = json.loads(raw_text.strip())
            return parsed
        except Exception as e:
            print(f"[Gemini API Notice] Using fallback explanation generator: {e}")

    # High-Fidelity Rule-Based Fallback Explanation
    category_titles = {
        "brute_force": "Brute-Force Authentication Attempt",
        "impossible_travel": "Geographical Velocity Anomaly (Impossible Travel)",
        "credential_stuffing": "Automated Credential Stuffing Attack",
        "lateral_movement": "Privileged Resource Access & Lateral Movement",
        "device_spoofing": "Device Fingerprint & OS Mismatch",
        "low_and_slow_exfiltration": "Low-and-Slow Data Exfiltration Attempt",
        "insider_drift": "Ambiguous Privilege Scope Expansion (Insider Drift)"
    }

    title = category_titles.get(attack_cat, f"High-Risk Anomaly ({attack_cat})")

    desc = f"Entity '{entity_id}' ({entity_type}) triggered a risk score of {risk_score}/100. "
    if attack_cat == "brute_force":
        desc += f"Detected {failed_logins} failed logins within 60 minutes from IP {ip}."
    elif attack_cat == "impossible_travel":
        desc += f"Access originated from {geo}, representing an implausible geographic distance within the time window."
    elif attack_cat == "credential_stuffing":
        desc += f"Attacker IP {ip} initiated rapid automated login requests across multiple accounts."
    elif attack_cat == "lateral_movement":
        desc += f"Entity accessed privileged endpoint '{resource}' outside baseline historical patterns."
    elif attack_cat == "device_spoofing":
        desc += f"Session used an unrecognized device fingerprint ({fingerprint[:35]}...)."
    elif attack_cat == "low_and_slow_exfiltration":
        desc += f"Off-hours access ({time_dev:.1f} std dev deviation) involving extended data retrieval from '{resource}'."
    else:
        desc += f"Gradual shift in resource access scope detected."

    mitigations = [
        f"Immediately terminate active session for {entity_id}",
        "Revoke session tokens and enforce mandatory step-up MFA",
        f"Isolate origin IP {ip} at network perimeter firewall"
    ]

    return {
        "threat_title": title,
        "attack_category": attack_cat,
        "threat_description": desc,
        "mitigation_steps": mitigations
    }
