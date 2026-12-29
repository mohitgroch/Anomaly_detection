import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  ShieldAlert,
  ShieldCheck,
  Activity,
  RefreshCw,
  Search,
  Filter,
  AlertTriangle,
  Cpu,
  Terminal,
  CheckCircle2,
  X,
  Zap,
  Globe,
  Eye,
  Radio,
  ChevronRight,
  BarChart3,
  Fingerprint,
  Crosshair,
  Server,
  Layers,
  FileText,
  Sliders,
  Play,
  Clock
} from 'lucide-react';

const API_BASE = '';

/* ═══════════════════════════════════════════════
   SENTINEL-AI — Honeywell Hackathon SOC Edition
   Enterprise Behavioral Anomaly Detection & AI Playbook
   ═══════════════════════════════════════════════ */

export default function App() {
  // ── State ────────────────────────────────────
  const [logs, setLogs] = useState([]);
  const [stats, setStats] = useState({
    total_scanned: 0,
    threats_detected: 0,
    anomaly_rate_pct: 0,
    false_positive_rate_estimate: '0.14% (Top 1% Budget)',
    cold_start_evaluated: 0,
    ml_evaluated: 0,
    model_status: 'Multi-Model Ensemble',
    llm_status: 'Active (Google Gemini 2.5 Flash)'
  });

  const [evaluation, setEvaluation] = useState(null);
  const [loading, setLoading] = useState(true);
  const [anomaliesOnly, setAnomaliesOnly] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedLog, setSelectedLog] = useState(null);
  const [retraining, setRetraining] = useState(false);
  const [retrainToast, setRetrainToast] = useState(null);
  const [activeTab, setActiveTab] = useState('feed'); // 'feed' | 'evaluation' | 'injector'
  const [selectedModel, setSelectedModel] = useState('isolation_forest');
  const [isEvaluating, setIsEvaluating] = useState(false);
  
  const [customLog, setCustomLog] = useState({
    entity_id: 'usr_042',
    entity_type: 'user',
    source_ip: '198.51.100.45',
    geo_location: 'AP-Northeast (Tokyo)',
    resource_accessed: '/api/v1/auth',
    auth_method: 'password',
    session_duration: 300,
    command_sequence: '["auth_request", "auth_failed"]',
    device_fingerprint: 'Windows 11 Pro | MAC: 00:1A:2B:3C:4D:5E',
    failed_logins_1h: 14,
    access_time_deviation: 4.5
  });
  const [submittingLog, setSubmittingLog] = useState(false);
  const [entityHistory, setEntityHistory] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(false);

  // ── Refs for fetch lifecycle ─────────────────
  const isFetchingRef = useRef(false);           // guard against overlapping poll cycles
  const evalAbortRef = useRef(null);             // AbortController for evaluation fetches

  // ── Light-weight poll: stats + logs only (fast, ~50ms) ──
  const fetchStatsAndLogs = useCallback(async () => {
    if (isFetchingRef.current) return;           // skip if previous cycle is still in-flight
    isFetchingRef.current = true;
    try {
      const [statsRes, logsRes] = await Promise.all([
        fetch(`${API_BASE}/api/stats`),
        fetch(`${API_BASE}/api/logs?limit=150&anomalies_only=${anomaliesOnly}${searchTerm ? `&search=${encodeURIComponent(searchTerm)}` : ''}`)
      ]);
      if (statsRes.ok) setStats(await statsRes.json());
      if (logsRes.ok) {
        const logsData = await logsRes.json();
        setLogs(logsData.logs || []);
      }
    } catch (err) {
      console.error("Error fetching SOC data:", err);
    } finally {
      setLoading(false);
      isFetchingRef.current = false;
    }
  }, [anomaliesOnly, searchTerm]);

  // ── Separate evaluation fetch (can be slow for LSTM) ──
  const fetchEvaluation = useCallback(async (modelType) => {
    // Abort any previous in-flight evaluation request
    if (evalAbortRef.current) evalAbortRef.current.abort();
    const controller = new AbortController();
    evalAbortRef.current = controller;

    setIsEvaluating(true);
    try {
      const res = await fetch(
        `${API_BASE}/api/evaluation?model_type=${modelType}`,
        { signal: controller.signal }
      );
      if (res.ok) setEvaluation(await res.json());
    } catch (err) {
      if (err.name !== 'AbortError') console.error("Evaluation fetch error:", err);
    } finally {
      if (!controller.signal.aborted) setIsEvaluating(false);
    }
  }, []);

  // Poll stats+logs every 4 seconds (cheap)
  useEffect(() => {
    fetchStatsAndLogs();
    const interval = setInterval(fetchStatsAndLogs, 4000);
    return () => clearInterval(interval);
  }, [fetchStatsAndLogs]);

  // Fetch evaluation once on mount, and again whenever the model selector changes
  useEffect(() => {
    fetchEvaluation(selectedModel);
    return () => { if (evalAbortRef.current) evalAbortRef.current.abort(); };
  }, [selectedModel, fetchEvaluation]);

  // Fetch entity history when a log is selected
  useEffect(() => {
    if (selectedLog) {
      const eid = selectedLog.entity_id || selectedLog.user_id;
      if (eid) {
        setLoadingHistory(true);
        fetch(`${API_BASE}/api/entity-history?entity_id=${encodeURIComponent(eid)}&limit=15`)
          .then(res => res.ok ? res.json() : { events: [] })
          .then(data => setEntityHistory(data.events || []))
          .catch(() => setEntityHistory([]))
          .finally(() => setLoadingHistory(false));
      }
    } else {
      setEntityHistory([]);
    }
  }, [selectedLog]);

  // ── Event Handlers ───────────────────────────
  const handleRetrain = async () => {
    setRetraining(true);
    try {
      const res = await fetch(`${API_BASE}/api/retrain`, { method: 'POST' });
      const data = await res.json();
      setRetrainToast(data.message || 'Baseline model retrained successfully.');
      fetchStatsAndLogs();
      setTimeout(() => setRetrainToast(null), 5000);
    } catch {
      setRetrainToast('Retraining failed. Check backend connection.');
    } finally {
      setRetraining(false);
    }
  };

  const handleSimulateAttack = async (type) => {
    try {
      const res = await fetch(`${API_BASE}/api/simulate-threat?attack_type=${type}&model_type=${selectedModel}`, { method: 'POST' });
      if (res.ok) {
        const detected = await res.json();
        fetchStatsAndLogs();
        if (detected.is_anomaly) setSelectedLog(detected);
      }
    } catch (err) {
      console.error("Error simulating attack:", err);
    }
  };

  const handleInjectCustomLog = async (e) => {
    e.preventDefault();
    setSubmittingLog(true);
    try {
      let parsedCmds = ["auth_request"];
      try {
        parsedCmds = JSON.parse(customLog.command_sequence);
      } catch {
        parsedCmds = [customLog.command_sequence];
      }

      const payload = {
        ...customLog,
        command_sequence: parsedCmds,
        session_duration: parseFloat(customLog.session_duration),
        failed_logins_1h: parseInt(customLog.failed_logins_1h),
        access_time_deviation: parseFloat(customLog.access_time_deviation),
        model_type: selectedModel
      };

      const res = await fetch(`${API_BASE}/api/detect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (res.ok) {
        const result = await res.json();
        fetchStatsAndLogs();
        setSelectedLog(result);
      }
    } catch (err) {
      console.error("Error submitting custom log:", err);
    } finally {
      setSubmittingLog(false);
    }
  };

  const getAttackBadgeColor = (category) => {
    switch (category?.toLowerCase()) {
      case 'brute_force': return 'bg-rose-500/10 text-rose-400 border-rose-500/30';
      case 'impossible_travel': return 'bg-purple-500/10 text-purple-400 border-purple-500/30';
      case 'credential_stuffing': return 'bg-amber-500/10 text-amber-400 border-amber-500/30';
      case 'lateral_movement': return 'bg-red-500/10 text-red-400 border-red-500/30';
      case 'device_spoofing': return 'bg-cyan-500/10 text-cyan-400 border-cyan-500/30';
      case 'low_and_slow_exfiltration': return 'bg-orange-500/10 text-orange-400 border-orange-500/30';
      case 'insider_drift': return 'bg-yellow-500/10 text-yellow-400 border-yellow-500/30';
      default: return 'bg-slate-500/10 text-slate-400 border-slate-500/30';
    }
  };

  const getEntityTypeBadge = (type) => {
    switch (type?.toLowerCase()) {
      case 'service_account': return 'bg-indigo-500/10 text-indigo-400 border-indigo-500/30';
      case 'edge_device': return 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30';
      default: return 'bg-blue-500/10 text-blue-400 border-blue-500/30';
    }
  };

  return (
    <div className="min-h-screen bg-[#050810] text-slate-100 font-sans selection:bg-cyan-500 selection:text-white flex flex-col">
      {/* ── Top Header Navigation ────────────────── */}
      <header className="border-b border-slate-800/80 bg-[#0A0F1C]/90 backdrop-blur sticky top-0 z-30 px-6 py-3.5 flex items-center justify-between shadow-2xl">
        <div className="flex items-center space-x-4">
          <div className="p-2.5 bg-gradient-to-tr from-blue-600 via-cyan-500 to-emerald-400 rounded-xl shadow-lg shadow-cyan-500/20 text-white">
            <ShieldAlert className="w-6 h-6 animate-pulse" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="text-lg font-extrabold tracking-tight bg-gradient-to-r from-white via-slate-200 to-cyan-400 bg-clip-text text-transparent">
                SENTINEL-AI SOC
              </h1>
            </div>
            <p className="text-xs text-slate-400 font-medium">Behavioral Anomaly Detection Engine</p>
          </div>
        </div>

        {/* Header Right Action Controls */}
        <div className="flex items-center space-x-4">
          <div className="flex items-center space-x-2 bg-[#0F1629] border border-slate-800 rounded-xl px-3 py-1.5 text-xs shadow-inner">
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            <span className="text-slate-400 hidden sm:inline font-medium">Engine:</span>
            <select
              value={selectedModel}
              onChange={(e) => {
                setIsEvaluating(true);
                setSelectedModel(e.target.value);
              }}
              className="bg-transparent text-slate-200 font-semibold focus:outline-none cursor-pointer"
            >
              <option value="isolation_forest" className="bg-[#0F1629]">Isolation Forest (Default)</option>
              <option value="ocsvm" className="bg-[#0F1629]">One-Class SVM</option>
              <option value="lof" className="bg-[#0F1629]">Local Outlier Factor (LOF)</option>
              <option value="lstm" className="bg-[#0F1629]">LSTM Autoencoder (Seq.)</option>
            </select>
          </div>

          <button
            onClick={handleRetrain}
            disabled={retraining}
            className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-gradient-to-r from-blue-600 via-cyan-600 to-blue-700 hover:from-blue-500 hover:to-cyan-500 text-white text-xs font-bold shadow-lg shadow-blue-500/20 transition-all transform active:scale-95 disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${retraining ? 'animate-spin' : ''}`} />
            <span>{retraining ? 'Retraining Baseline...' : 'Retrain Baseline'}</span>
          </button>
        </div>
      </header>

      {/* Decorative Scanline Bar */}
      <div className="scanline-bar" />

      {/* Retrain Toast Notification */}
      {retrainToast && (
        <div className="bg-emerald-500/15 border-b border-emerald-500/30 text-emerald-300 text-xs px-6 py-2.5 flex items-center justify-between animate-fadeIn">
          <div className="flex items-center space-x-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            <span className="font-semibold">{retrainToast}</span>
          </div>
          <button onClick={() => setRetrainToast(null)} className="hover:text-white"><X className="w-4 h-4" /></button>
        </div>
      )}

      {/* ── Main Workspace Dashboard ────────────────── */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 space-y-6">
        
        {/* Metric Cards Row */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="metric-card">
            <div className="glow-orb bg-cyan-500 w-24 h-24 -top-8 -right-8" />
            <div className="flex items-center justify-between">
              <div>
                <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Total Events Scanned</p>
                <p className="text-3xl font-extrabold text-white mt-1">{stats.total_scanned.toLocaleString()}</p>
                <p className="text-[11px] text-slate-400 mt-1 flex items-center gap-1.5 font-medium">
                  <span className="pulse-dot bg-cyan-400" /> Real-Time Telemetry Stream
                </p>
              </div>
              <div className="p-3 bg-cyan-500/10 text-cyan-400 rounded-xl border border-cyan-500/20">
                <Server className="w-6 h-6" />
              </div>
            </div>
          </div>

          <div className="metric-card danger">
            <div className="glow-orb bg-rose-500 w-24 h-24 -top-8 -right-8" />
            <div className="flex items-center justify-between">
              <div>
                <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Threats Flagged</p>
                <div className="flex items-baseline space-x-2 mt-1">
                  <p className="text-3xl font-extrabold text-rose-400">{stats.threats_detected.toLocaleString()}</p>
                  <span className="text-xs text-rose-400/90 font-bold">({stats.anomaly_rate_pct}%)</span>
                </div>
                <p className="text-[11px] text-slate-400 mt-1">Target Class Imbalance: 2.5%</p>
              </div>
              <div className="p-3 bg-rose-500/10 text-rose-400 rounded-xl border border-rose-500/20">
                <AlertTriangle className="w-6 h-6 animate-bounce" />
              </div>
            </div>
          </div>

          <div className="metric-card success">
            <div className="glow-orb bg-emerald-500 w-24 h-24 -top-8 -right-8" />
            <div className="flex items-center justify-between">
              <div>
                <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Analyst FPR Budget</p>
                <p className="text-3xl font-extrabold text-emerald-400 mt-1">{stats.false_positive_rate_estimate.split(' ')[0]}</p>
                <p className="text-[11px] text-slate-400 mt-1">Calibrated for Top 1% Alert Budget</p>
              </div>
              <div className="p-3 bg-emerald-500/10 text-emerald-400 rounded-xl border border-emerald-500/20">
                <BarChart3 className="w-6 h-6" />
              </div>
            </div>
          </div>

          <div className="metric-card">
            <div className="glow-orb bg-purple-500 w-24 h-24 -top-8 -right-8" />
            <div className="flex items-center justify-between">
              <div>
                <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Evaluation</p>
                <div className="flex items-center space-x-3 mt-1 text-sm font-bold">
                  <span className="text-cyan-400">ML: {stats.ml_evaluated}</span>
                  <span className="text-amber-400">Cold: {stats.cold_start_evaluated}</span>
                </div>
              </div>
              <div className="p-3 bg-purple-500/10 text-purple-400 rounded-xl border border-purple-500/20">
                <Layers className="w-6 h-6" />
              </div>
            </div>
          </div>
        </div>

        {/* Threat Simulator Toolbar */}
        <div className="glass-panel rounded-2xl p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-2">
              <Zap className="w-4 h-4 text-amber-400" />
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-200">
                Attack Simulator (7 Injected Taxonomies)
              </h3>
            </div>
            <span className="text-[11px] text-slate-400">Inject live attack events to evaluate real-time ML detection</span>
          </div>

          <div className="flex flex-wrap gap-2">
            {[
              { id: 'brute_force', label: 'Brute Force', color: 'hover:border-rose-500 text-rose-400' },
              { id: 'impossible_travel', label: 'Imp. Travel', color: 'hover:border-purple-500 text-purple-400' },
              { id: 'credential_stuffing', label: 'Cred Stuffing', color: 'hover:border-amber-500 text-amber-400' },
              { id: 'lateral_movement', label: 'Lateral Mov.', color: 'hover:border-red-500 text-red-400' },
              { id: 'device_spoofing', label: 'Dev Spoofing', color: 'hover:border-cyan-500 text-cyan-400' },
              { id: 'low_and_slow_exfiltration', label: 'Low & Slow Exfil', color: 'hover:border-orange-500 text-orange-400' },
              { id: 'insider_drift', label: 'Insider Drift', color: 'hover:border-yellow-500 text-yellow-400' },
            ].map((btn) => (
              <button
                key={btn.id}
                onClick={() => handleSimulateAttack(btn.id)}
                className={`px-3.5 py-1.5 rounded-xl bg-slate-900/90 border border-slate-800 text-xs font-bold transition-all hover:bg-slate-800 transform active:scale-95 ${btn.color}`}
              >
                + Inject {btn.label}
              </button>
            ))}
          </div>
        </div>

        {/* Tab Switcher & Search Bar */}
        <div className="flex flex-col sm:flex-row items-center justify-between gap-4 border-b border-slate-800 pb-3">
          <div className="flex space-x-2">
            <button
              onClick={() => setActiveTab('feed')}
              className={`tab-btn ${activeTab === 'feed' ? 'active' : ''}`}
            >
              <span className="flex items-center gap-1.5"><Radio className="w-3.5 h-3.5" /> Live Threat Feed</span>
            </button>

            <button
              onClick={() => setActiveTab('evaluation')}
              className={`tab-btn ${activeTab === 'evaluation' ? 'active' : ''}`}
            >
              <span className="flex items-center gap-1.5"><BarChart3 className="w-3.5 h-3.5" /> ML Evaluation Metrics</span>
            </button>

            <button
              onClick={() => setActiveTab('injector')}
              className={`tab-btn ${activeTab === 'injector' ? 'active' : ''}`}
            >
              <span className="flex items-center gap-1.5"><Sliders className="w-3.5 h-3.5" /> Custom Telemetry Injector</span>
            </button>
          </div>

          {/* Search & Filter */}
          {activeTab === 'feed' && (
            <div className="flex items-center space-x-3 w-full sm:w-auto">
              <div className="relative flex-1 sm:flex-initial">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  placeholder="Search entity, IP, resource, category..."
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  className="form-input pl-9 pr-4 py-2 w-full sm:w-64"
                />
              </div>

              <button
                onClick={() => setAnomaliesOnly(!anomaliesOnly)}
                className={`btn-ghost ${anomaliesOnly ? 'border-rose-500/40 text-rose-400 bg-rose-500/10' : ''}`}
              >
                <Filter className="w-3.5 h-3.5" />
                <span>Anomalies Only</span>
              </button>
            </div>
          )}
        </div>

        {/* ── TAB 1: Live Threat Feed Table ─────────────── */}
        {activeTab === 'feed' && (
          <div className="glass-panel-elevated rounded-2xl overflow-hidden shadow-2xl relative">
            <div className="overflow-x-auto">
              <table className="soc-table">
                <thead>
                  <tr>
                    <th>Status</th>
                    <th>Entity ID & Type</th>
                    <th>Attack Taxonomy</th>
                    <th>Origin IP & Geo</th>
                    <th>Resource Accessed</th>
                    <th>Risk Score</th>
                    <th className="text-right">Details</th>
                  </tr>
                </thead>
                <tbody>
                  {loading ? (
                    <tr>
                      <td colSpan={7} className="py-12 text-center text-slate-400">
                        <RefreshCw className="w-6 h-6 animate-spin mx-auto text-cyan-400 mb-2" />
                        Loading live security log telemetry stream...
                      </td>
                    </tr>
                  ) : logs.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="py-12 text-center text-slate-400">
                        <ShieldCheck className="w-8 h-8 mx-auto text-emerald-400 mb-2" />
                        No security logs match the current search filter.
                      </td>
                    </tr>
                  ) : (
                    logs.map((log) => {
                      const isAnomaly = log.is_anomaly === 1;
                      const risk = log.risk_score || 15.0;
                      return (
                        <tr
                          key={log.log_id}
                          onClick={() => setSelectedLog(log)}
                          className={isAnomaly ? 'anomaly-row cursor-pointer' : 'cursor-pointer'}
                        >
                          {/* Status */}
                          <td>
                            {isAnomaly ? (
                              <span className="status-badge anomaly">ANOMALY</span>
                            ) : (
                              <span className="status-badge normal">NORMAL</span>
                            )}
                          </td>

                          {/* Entity ID & Type */}
                          <td>
                            <div className="font-bold text-slate-200">{log.entity_id || log.user_id}</div>
                            <span className={`inline-block px-1.5 py-0.2 text-[9px] rounded font-medium border mt-0.5 ${getEntityTypeBadge(log.entity_type)}`}>
                              {log.entity_type || 'user'}
                            </span>
                          </td>

                          {/* Attack Taxonomy */}
                          <td>
                            {isAnomaly ? (
                              <span className={`inline-block px-2 py-0.5 rounded text-[10px] font-bold border ${getAttackBadgeColor(log.attack_category)}`}>
                                {log.attack_category || 'anomaly'}
                              </span>
                            ) : (
                              <span className="text-slate-500 text-[11px]">—</span>
                            )}
                          </td>

                          {/* IP & Geo */}
                          <td>
                            <div className="font-mono text-slate-300">{log.source_ip || log.ip_address}</div>
                            <div className="text-[11px] text-slate-400">{log.geo_location || log.geolocation}</div>
                          </td>

                          {/* Resource */}
                          <td className="font-mono text-slate-300 max-w-[180px] truncate">
                            {log.resource_accessed || '/api/v1/auth'}
                          </td>

                          {/* Risk Score */}
                          <td>
                            <div className="flex items-center space-x-2.5">
                              <div className="w-14 bg-slate-900 rounded-full h-1.5 overflow-hidden">
                                <div
                                  className={`risk-bar-fill ${risk >= 60 ? 'high' : 'low'}`}
                                  style={{ width: `${Math.min(100, risk)}%` }}
                                />
                              </div>
                              <span className={`font-mono text-xs font-extrabold ${
                                risk >= 75 ? 'text-rose-400' : risk >= 50 ? 'text-amber-400' : 'text-slate-300'
                              }`}>
                                {risk}
                              </span>
                            </div>
                          </td>

                          {/* Action Details */}
                          <td className="text-right">
                            <button className="p-1.5 text-slate-400 hover:text-cyan-400 rounded-lg hover:bg-slate-800 transition-all">
                              <ChevronRight className="w-4 h-4" />
                            </button>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* ── TAB 2: ML Evaluation Metrics ─────────────── */}
        {activeTab === 'evaluation' && evaluation && (
          <div className="space-y-6 relative">
            {isEvaluating && (
              <div className="absolute inset-0 bg-[#050810]/60 backdrop-blur-sm z-10 flex items-center justify-center rounded-2xl">
                <div className="flex flex-col items-center">
                  <RefreshCw className="w-8 h-8 animate-spin text-cyan-400 mb-4" />
                  <span className="text-cyan-400 font-medium">Re-evaluating model metrics...</span>
                </div>
              </div>
            )}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
              <div className="glass-panel rounded-2xl p-5 flex flex-col justify-between h-full">
                <p className="text-[10px] text-slate-400 uppercase font-bold tracking-widest mb-4 border-b border-slate-800 pb-2">Model Performance</p>
                <div className="grid grid-cols-2 gap-4 mt-1">
                  <div>
                    <span className="block text-3xl font-extrabold text-cyan-400 tracking-tight">{evaluation.metrics.accuracy}%</span>
                    <span className="block text-[11px] text-slate-500 font-medium mt-1">Accuracy</span>
                  </div>
                  <div>
                    <span className="block text-3xl font-extrabold text-emerald-400 tracking-tight">{evaluation.metrics.precision}%</span>
                    <span className="block text-[11px] text-slate-500 font-medium mt-1">Precision</span>
                  </div>
                </div>
              </div>

              <div className="glass-panel rounded-2xl p-5 flex flex-col justify-between h-full">
                <p className="text-[10px] text-slate-400 uppercase font-bold tracking-widest mb-4 border-b border-slate-800 pb-2">Detection Consistency</p>
                <div className="grid grid-cols-2 gap-4 mt-1">
                  <div>
                    <span className="block text-3xl font-extrabold text-emerald-400 tracking-tight">{evaluation.metrics.recall}%</span>
                    <span className="block text-[11px] text-slate-500 font-medium mt-1">Recall</span>
                  </div>
                  <div>
                    <span className="block text-3xl font-extrabold text-purple-400 tracking-tight">{evaluation.metrics.f1_score}%</span>
                    <span className="block text-[11px] text-slate-500 font-medium mt-1">F1 Score</span>
                  </div>
                </div>
              </div>

              <div className="glass-panel rounded-2xl p-5 flex flex-col justify-between h-full">
                <p className="text-[10px] text-slate-400 uppercase font-bold tracking-widest mb-4 border-b border-slate-800 pb-2">Operational Metrics</p>
                <div className="grid grid-cols-2 gap-4 mt-1">
                  <div>
                    <span className="block text-3xl font-extrabold text-amber-400 tracking-tight">{evaluation.metrics.false_positive_rate_top_1pct_budget}</span>
                    <span className="block text-[11px] text-slate-500 font-medium mt-1">Budget FPR</span>
                  </div>
                  <div>
                    <span className="block text-3xl font-extrabold text-rose-400 tracking-tight">{evaluation.metrics.attack_classification_accuracy}</span>
                    <span className="block text-[11px] text-slate-500 font-medium mt-1">Classification</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Confusion Matrix */}
            <div className="glass-panel-elevated rounded-2xl p-6 space-y-4">
              <h3 className="text-sm font-bold text-slate-200 flex items-center space-x-2">
                <FileText className="w-4 h-4 text-cyan-400" />
                <span>Confusion Matrix Benchmark ({evaluation.total_samples.toLocaleString()} Dataset Events)</span>
              </h3>

              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-center font-mono">
                <div className="bg-emerald-500/10 border border-emerald-500/30 rounded-xl p-4">
                  <p className="text-xs text-emerald-400 font-sans uppercase font-bold">True Positives (TP)</p>
                  <p className="text-3xl font-extrabold text-emerald-300 mt-1">{evaluation.confusion_matrix.true_positives}</p>
                </div>
                <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                  <p className="text-xs text-slate-400 font-sans uppercase font-bold">True Negatives (TN)</p>
                  <p className="text-3xl font-extrabold text-slate-200 mt-1">{evaluation.confusion_matrix.true_negatives}</p>
                </div>
                <div className="bg-amber-500/10 border border-amber-500/30 rounded-xl p-4">
                  <p className="text-xs text-amber-400 font-sans uppercase font-bold">False Positives (FP)</p>
                  <p className="text-3xl font-extrabold text-amber-300 mt-1">{evaluation.confusion_matrix.false_positives}</p>
                </div>
                <div className="bg-rose-500/10 border border-rose-500/30 rounded-xl p-4">
                  <p className="text-xs text-rose-400 font-sans uppercase font-bold">False Negatives (FN)</p>
                  <p className="text-3xl font-extrabold text-rose-300 mt-1">{evaluation.confusion_matrix.false_negatives}</p>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ── TAB 3: Custom Telemetry Injector ──────────── */}
        {activeTab === 'injector' && (
          <div className="glass-panel-elevated rounded-2xl p-6 space-y-6">
            <h3 className="text-sm font-bold text-slate-200 flex items-center space-x-2">
              <Sliders className="w-4 h-4 text-cyan-400" />
              <span>Submit Custom Access Log Telemetry</span>
            </h3>

            <form onSubmit={handleInjectCustomLog} className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
              <div>
                <label className="form-label">Entity ID</label>
                <input
                  type="text"
                  value={customLog.entity_id}
                  onChange={(e) => setCustomLog({ ...customLog, entity_id: e.target.value, user_id: e.target.value })}
                  className="form-input"
                  required
                />
              </div>

              <div>
                <label className="form-label">Entity Type</label>
                <select
                  value={customLog.entity_type}
                  onChange={(e) => setCustomLog({ ...customLog, entity_type: e.target.value })}
                  className="form-input"
                >
                  <option value="user">user</option>
                  <option value="service_account">service_account</option>
                  <option value="edge_device">edge_device</option>
                </select>
              </div>

              <div>
                <label className="form-label">Source IP Address</label>
                <input
                  type="text"
                  value={customLog.source_ip}
                  onChange={(e) => setCustomLog({ ...customLog, source_ip: e.target.value, ip_address: e.target.value })}
                  className="form-input"
                  required
                />
              </div>

              <div>
                <label className="form-label">Geo Location</label>
                <input
                  type="text"
                  value={customLog.geo_location}
                  onChange={(e) => setCustomLog({ ...customLog, geo_location: e.target.value, geolocation: e.target.value })}
                  className="form-input"
                  required
                />
              </div>

              <div>
                <label className="form-label">Resource Accessed</label>
                <input
                  type="text"
                  value={customLog.resource_accessed}
                  onChange={(e) => setCustomLog({ ...customLog, resource_accessed: e.target.value })}
                  className="form-input"
                  required
                />
              </div>

              <div>
                <label className="form-label">Device Fingerprint</label>
                <input
                  type="text"
                  value={customLog.device_fingerprint}
                  onChange={(e) => setCustomLog({ ...customLog, device_fingerprint: e.target.value, device_id: e.target.value })}
                  className="form-input"
                  required
                />
              </div>

              <div>
                <label className="form-label">Failed Logins (Last 1h)</label>
                <input
                  type="number"
                  value={customLog.failed_logins_1h}
                  onChange={(e) => setCustomLog({ ...customLog, failed_logins_1h: e.target.value })}
                  className="form-input"
                  required
                />
              </div>

              <div>
                <label className="form-label">Access Time Deviation (std dev)</label>
                <input
                  type="number"
                  step="0.1"
                  value={customLog.access_time_deviation}
                  onChange={(e) => setCustomLog({ ...customLog, access_time_deviation: e.target.value })}
                  className="form-input"
                  required
                />
              </div>

              <div>
                <label className="form-label">Session Duration (seconds)</label>
                <input
                  type="number"
                  value={customLog.session_duration}
                  onChange={(e) => setCustomLog({ ...customLog, session_duration: e.target.value })}
                  className="form-input"
                  required
                />
              </div>

              <div className="md:col-span-3 flex justify-end">
                <button
                  type="submit"
                  disabled={submittingLog}
                  className="btn-primary"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>{submittingLog ? 'Analyzing Event...' : 'Submit & Analyze Telemetry'}</span>
                </button>
              </div>
            </form>
          </div>
        )}
      </main>

      {/* ── Slide-Over Detail Modal ───── */}
      {selectedLog && (
        <div className="modal-backdrop" onClick={(e) => e.target === e.currentTarget && setSelectedLog(null)}>
          <div className="modal-content">
            {/* Sticky Top Header */}
            <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between shrink-0 bg-[#0F1629]/95 backdrop-blur z-10">
              <div>
                <span className="text-[10px] font-bold font-mono text-cyan-400">{selectedLog.log_id}</span>
                <h2 className="text-base font-extrabold text-white mt-0.5 flex items-center gap-2">
                  <span>{selectedLog.entity_id || selectedLog.user_id}</span>
                  <span className={`text-[10px] font-bold px-2 py-0.5 rounded border uppercase ${getEntityTypeBadge(selectedLog.entity_type)}`}>
                    {selectedLog.entity_type || 'user'}
                  </span>
                </h2>
              </div>
              <button
                onClick={() => setSelectedLog(null)}
                className="p-2 text-slate-400 hover:text-white rounded-lg hover:bg-slate-800/80 transition-all"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Scrollable Body Content */}
            <div className="p-6 overflow-y-auto space-y-5 flex-1">
              {/* Threat Classification & Gemini Explanation */}
              {selectedLog.is_anomaly === 1 && selectedLog.explainability && (
                <div className="bg-rose-500/10 border border-rose-500/30 rounded-2xl p-4 space-y-3 shadow-lg">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-extrabold text-rose-400 uppercase tracking-wider flex items-center gap-1.5">
                      <AlertTriangle className="w-4 h-4 animate-pulse" />
                      {selectedLog.explainability.threat_title || selectedLog.attack_category}
                    </span>
                    <span className="text-xs font-mono text-rose-400 font-bold px-2 py-0.5 bg-rose-500/20 rounded border border-rose-500/30">
                      Risk Score: {selectedLog.risk_score}/100
                    </span>
                  </div>

                  <p className="text-xs text-slate-200 leading-relaxed font-sans">
                    {selectedLog.explainability.threat_description}
                  </p>

                  {/* Mitigation Playbook */}
                  <div className="space-y-1.5 pt-2.5 border-t border-rose-500/20">
                    <p className="text-[11px] font-bold text-rose-300 uppercase tracking-wider">Recommended SOC Actions:</p>
                    <ul className="text-xs text-slate-300 space-y-1.5 pl-4 list-disc font-sans">
                      {selectedLog.explainability.mitigation_steps?.map((step, i) => (
                        <li key={i}>{step}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              )}

              {/* Feature Attribution Contribution (Compact 2-Column Grid) */}
              {selectedLog.feature_weights && (
                <div className="bg-slate-900/90 border border-slate-800 rounded-2xl p-4 space-y-3">
                  <div className="flex items-center justify-between border-b border-slate-800/80 pb-2">
                    <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider">Feature Attribution Weights</h4>
                    <span className="text-[10px] text-slate-400 font-mono">Relative Anomaly Score %</span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                    {Object.entries(selectedLog.feature_weights).map(([k, v]) => (
                      <div key={k} className="space-y-1 bg-slate-950/60 p-2.5 rounded-xl border border-slate-800/60">
                        <div className="flex justify-between text-[11px] text-slate-400 font-medium">
                          <span className="capitalize">{k.replace('_weight', '').replace('_', ' ')}</span>
                          <span className="font-mono font-bold text-cyan-300">{(v * 100).toFixed(0)}%</span>
                        </div>
                        <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
                          <div className="bg-gradient-to-r from-cyan-500 to-blue-500 h-full rounded-full" style={{ width: `${v * 100}%` }} />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Telemetry Payload Breakdown */}
              <div className="bg-[#0F1629] border border-slate-800 rounded-2xl p-5 space-y-4 shadow-inner">
                <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                  <h4 className="text-xs font-extrabold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                    <Server className="w-4 h-4 text-cyan-400" />
                    <span>Raw Telemetry Attributes</span>
                  </h4>
                  <span className="text-[10px] font-mono text-slate-400 bg-slate-900 border border-slate-800 px-2 py-0.5 rounded font-semibold">
                    Schema v2.0
                  </span>
                </div>

                {/* Grid Attributes */}
                <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
                  <div className="bg-slate-900/90 border border-slate-800/90 rounded-xl p-3">
                    <p className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Origin IP</p>
                    <p className="text-xs font-mono font-bold text-cyan-300 mt-1">{selectedLog.source_ip || selectedLog.ip_address}</p>
                  </div>

                  <div className="bg-slate-900/90 border border-slate-800/90 rounded-xl p-3">
                    <p className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Geo Location</p>
                    <p className="text-xs font-semibold text-slate-200 mt-1">{selectedLog.geo_location || selectedLog.geolocation}</p>
                  </div>

                  <div className="bg-slate-900/90 border border-slate-800/90 rounded-xl p-3">
                    <p className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Auth Method</p>
                    <p className="text-xs font-semibold text-slate-200 mt-1 capitalize">{selectedLog.auth_method || 'password'}</p>
                  </div>

                  <div className="bg-slate-900/90 border border-slate-800/90 rounded-xl p-3">
                    <p className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Failed Logins (1h)</p>
                    <p className="text-xs font-mono font-bold text-slate-200 mt-1">{selectedLog.failed_logins_1h}</p>
                  </div>

                  <div className="bg-slate-900/90 border border-slate-800/90 rounded-xl p-3">
                    <p className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Time Deviation</p>
                    <p className="text-xs font-mono font-bold text-slate-200 mt-1">{selectedLog.access_time_deviation} std dev</p>
                  </div>

                  <div className="bg-slate-900/90 border border-slate-800/90 rounded-xl p-3">
                    <p className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Session Duration</p>
                    <p className="text-xs font-mono font-bold text-slate-200 mt-1">{selectedLog.session_duration ? `${selectedLog.session_duration}s` : '300s'}</p>
                  </div>
                </div>

                {/* Full Width Long Attributes */}
                <div className="space-y-3 pt-1">
                  <div className="bg-slate-900/90 border border-slate-800/90 rounded-xl p-3">
                    <p className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Resource Accessed</p>
                    <p className="text-xs font-mono font-bold text-cyan-400 mt-1 break-all">{selectedLog.resource_accessed || '/api/v1/auth'}</p>
                  </div>

                  <div className="bg-slate-900/90 border border-slate-800/90 rounded-xl p-3">
                    <p className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Device Fingerprint</p>
                    <p className="text-xs font-mono text-slate-300 mt-1 break-all">{selectedLog.device_fingerprint || selectedLog.device_id}</p>
                  </div>

                  {selectedLog.command_sequence && (
                    <div className="bg-slate-900/90 border border-slate-800/90 rounded-xl p-3">
                      <p className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">Executed Command Sequence</p>
                      <div className="flex flex-wrap gap-1.5 mt-1.5">
                        {(Array.isArray(selectedLog.command_sequence)
                          ? selectedLog.command_sequence
                          : [selectedLog.command_sequence]
                        ).map((cmd, i) => (
                          <span key={i} className="px-2.5 py-1 text-[11px] font-mono font-semibold bg-slate-950 border border-slate-800 text-cyan-300 rounded-md">
                            {cmd}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {/* Entity Access Timeline (Deliverable #6) */}

              {/* Entity Access Timeline (Deliverable #6) */}
              <div className="bg-[#0F1629] border border-slate-800 rounded-2xl p-5 space-y-4 shadow-inner">
                <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                  <h4 className="text-xs font-extrabold text-slate-200 uppercase tracking-wider flex items-center gap-2">
                    <Clock className="w-4 h-4 text-purple-400" />
                    <span>Entity Access Timeline</span>
                  </h4>
                  <span className="text-[10px] font-mono text-slate-400 bg-slate-900 border border-slate-800 px-2 py-0.5 rounded font-semibold">
                    {entityHistory.length} events
                  </span>
                </div>

                {loadingHistory ? (
                  <div className="flex items-center justify-center py-6 text-slate-400 text-xs">
                    <RefreshCw className="w-4 h-4 animate-spin mr-2" /> Loading entity history...
                  </div>
                ) : entityHistory.length === 0 ? (
                  <p className="text-xs text-slate-500 py-4 text-center">No historical events found for this entity.</p>
                ) : (
                  <div className="max-h-64 overflow-y-auto space-y-2 pr-1 scrollbar-thin">
                    {entityHistory.map((evt, idx) => {
                      const evtAnomaly = evt.is_anomaly === 1;
                      const evtRisk = evt.risk_score || 15;
                      const isCurrentLog = evt.log_id === selectedLog.log_id;
                      return (
                        <div
                          key={evt.log_id || idx}
                          className={`flex items-center gap-3 px-3 py-2.5 rounded-xl border text-xs transition-all ${
                            isCurrentLog
                              ? 'bg-cyan-500/10 border-cyan-500/30'
                              : evtAnomaly
                              ? 'bg-rose-500/5 border-rose-500/20 hover:bg-rose-500/10'
                              : 'bg-slate-900/60 border-slate-800/60 hover:bg-slate-800/60'
                          }`}
                        >
                          {/* Status dot */}
                          <div className={`w-2 h-2 rounded-full shrink-0 ${evtAnomaly ? 'bg-rose-400 animate-pulse' : 'bg-emerald-400'}`} />

                          {/* Timestamp */}
                          <span className="font-mono text-[10px] text-slate-400 shrink-0 w-28 truncate">
                            {evt.timestamp ? new Date(evt.timestamp).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '—'}
                          </span>

                          {/* Resource */}
                          <span className="font-mono text-[11px] text-slate-300 truncate flex-1">
                            {evt.resource_accessed || '/api/v1/auth'}
                          </span>

                          {/* Geo */}
                          <span className="text-[10px] text-slate-400 truncate hidden sm:block w-24">
                            {evt.geo_location || evt.geolocation || '—'}
                          </span>

                          {/* Risk Score */}
                          <div className="flex items-center gap-1.5 shrink-0">
                            <div className="w-10 bg-slate-800 rounded-full h-1 overflow-hidden">
                              <div
                                className={`h-full rounded-full ${evtRisk >= 60 ? 'bg-rose-500' : 'bg-emerald-500'}`}
                                style={{ width: `${Math.min(100, evtRisk)}%` }}
                              />
                            </div>
                            <span className={`font-mono text-[10px] font-extrabold w-6 text-right ${evtRisk >= 75 ? 'text-rose-400' : evtRisk >= 50 ? 'text-amber-400' : 'text-slate-400'}`}>
                              {evtRisk}
                            </span>
                          </div>

                          {/* Attack badge (anomalies only) */}
                          {evtAnomaly && (
                            <span className="text-[9px] font-bold text-rose-400 bg-rose-500/10 border border-rose-500/20 px-1.5 py-0.5 rounded shrink-0 uppercase">
                              {evt.attack_category || 'anomaly'}
                            </span>
                          )}

                          {isCurrentLog && (
                            <span className="text-[9px] font-bold text-cyan-400 bg-cyan-500/10 border border-cyan-500/20 px-1.5 py-0.5 rounded shrink-0">
                              CURRENT
                            </span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>

            {/* Sticky Bottom Footer */}
            <div className="px-6 py-3.5 border-t border-slate-800 shrink-0 bg-[#0F1629]/95 backdrop-blur flex justify-end">
              <button
                onClick={() => setSelectedLog(null)}
                className="btn-ghost text-xs py-1.5 px-4"
              >
                Close Incident Details
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
