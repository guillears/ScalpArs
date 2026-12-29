"""
SCALPARS Trading Platform - Database
"""
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, declarative_base
from config import settings
import asyncio

# Aug-24 (33): single-process FAIR write queue for SQLite. The Aug-24 22:00 incident: a live
# close burned 5x5s busy-timeouts ("database is locked") while the 1s monitor loop streamed
# small commits — SQLite's busy handler POLLS, so a waiting writer loses every re-acquire race
# to a high-frequency writer. asyncio.Lock wakes waiters FIFO, so routing every commit through
# locked_commit() makes the queue fair: a close waits at most one in-flight commit, never 35s.
# NEVER call locked_commit while holding db_write_lock (it is not reentrant) — the lock must
# only ever be taken inside this helper.
db_write_lock = asyncio.Lock()

async def locked_execute_commit(session, statement):
    """Execute ONE write statement AND commit under a single fair-lock hold. For sessions
    that write via execute(): SQLite takes the file write-lock at EXECUTE time, so executing
    first and queueing at the fair lock afterwards INVERTS priority — the session holds the
    file lock while waiting behind another commit, which then burns a busy_timeout against
    it (the 5.0-5.3s [TXN_HOLD] class named by telemetry, Aug-25). Lock-first removes the
    inversion. NEVER call while holding db_write_lock."""
    import time as _t
    _w0 = _t.monotonic()
    async with db_write_lock:
        _w = _t.monotonic() - _w0
        if _w > 1.0:
            import logging
            logging.getLogger(__name__).warning(f"[DB_QUEUE_SLOW] execute+commit waited {_w:.2f}s in the fair write queue")
        _res = await session.execute(statement)
        await session.commit()
        return _res   # ⏪ Oct-6: the result (rowcount) for callers that check a write landed; existing callers ignore it


async def locked_write_commit(session, work):
    """Lock-first for a MULTI-statement write (DECISION_LOG 492): take the fair lock, THEN run
    `await work(session)` (every execute / add) and commit — the same no-inversion rule as
    locked_execute_commit, for writes that are more than one statement (e.g. delete-all + re-insert).
    Keep `work` DB-only and short (no network, no sleeps): it runs while every other writer waits.
    On an exception the session is rolled back INSIDE the lock (the file lock is released before the
    next writer starts) and the exception is re-raised. NEVER call while holding db_write_lock."""
    import time as _t
    _w0 = _t.monotonic()
    async with db_write_lock:
        _w = _t.monotonic() - _w0
        if _w > 1.0:
            import logging
            logging.getLogger(__name__).warning(f"[DB_QUEUE_SLOW] write+commit waited {_w:.2f}s in the fair write queue")
        try:
            await work(session)
            await session.commit()
        except BaseException:
            try:
                await session.rollback()
            except Exception:
                pass
            raise

async def locked_commit(session) -> None:
    """Commit under the process-wide fair write lock. Use for EVERY commit on the SQLite DB."""
    import time as _t
    _w0 = _t.monotonic()
    async with db_write_lock:
        _wait = _t.monotonic() - _w0
        if _wait > 1.0:
            import logging
            logging.getLogger(__name__).warning(f"[DB_QUEUE_SLOW] commit waited {_wait:.2f}s in the fair write queue")
        await session.commit()

# Create async engine with SQLite concurrency settings.
#
# busy_timeout=5s is an intentional BOUND on how long a writer will wait for the
# SQLite write lock before failing.  The previous value of 60s was chosen to
# maximise the odds of eventually getting through, but it turned lock starvation
# into multi-minute silent stalls because close_position could wait up to
# 60s * 5 attempts = 5 minutes while scan_loop kept hammering the lock with
# tiny per-pair commits (see Apr 11 NEARUSDT incident).
#
# 5s strikes a balance: most commits still complete on the first attempt because
# typical contention windows are sub-second, but worst-case close_position stalls
# are now bounded to ~25s (5 attempts * 5s) instead of ~5 minutes.
#
# Must match the PRAGMA busy_timeout in init_db.
engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,
    future=True,
    connect_args={"timeout": 5},
)

# Aug-25 (36): WRITE-TRANSACTION HOLD TELEMETRY. Three live closes starved 35s+ behind a
# single long-lived write transaction; the commit queue can't see it (the SQLite file lock is
# taken at first WRITE, i.e. flush time, and held until that session commits). These passive
# listeners stamp each connection's first write statement and log [TXN_HOLD] when the write→
# commit span exceeds 3s — naming the holder instead of guessing. Fail-open everywhere.
from sqlalchemy import event as _sa_event
import time as _tx_time
import logging as _tx_logging
_txn_first_write = {}

def _install_txn_telemetry(sync_engine):
    @_sa_event.listens_for(sync_engine, "after_cursor_execute")
    def _stmt(conn, cursor, statement, parameters, context, executemany):
        try:
            _st = (statement or "").lstrip()[:10].upper()
            if _st.startswith(("INSERT", "UPDATE", "DELETE", "REPLACE")):
                k = id(conn)
                if k not in _txn_first_write:
                    _txn_first_write[k] = (_tx_time.monotonic(), (statement or "")[:110])
        except Exception:
            pass

    def _txn_end(conn, kind):
        try:
            v = _txn_first_write.pop(id(conn), None)
            if v is not None:
                _dur = _tx_time.monotonic() - v[0]
                if _dur > 3.0:
                    _tx_logging.getLogger("database").warning(
                        f"[TXN_HOLD] write transaction held {_dur:.1f}s before {kind} — first write: {v[1]}")
        except Exception:
            pass

    @_sa_event.listens_for(sync_engine, "commit")
    def _cm(conn):
        _txn_end(conn, "COMMIT")

    @_sa_event.listens_for(sync_engine, "rollback")
    def _rb(conn):
        _txn_end(conn, "ROLLBACK")

_install_txn_telemetry(engine.sync_engine)

# Async session factory
AsyncSessionLocal = sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False
)

# Base class for models
Base = declarative_base()


async def init_db():
    """Initialize database tables"""
    # Enable WAL mode for better concurrent read/write performance
    # WAL allows readers and writers to operate simultaneously without blocking
    async with engine.begin() as conn:
        from sqlalchemy import text as _wal_text
        await conn.execute(_wal_text("PRAGMA journal_mode=WAL"))
        await conn.execute(_wal_text("PRAGMA busy_timeout=5000"))
        await conn.execute(_wal_text("PRAGMA synchronous=NORMAL"))
        await conn.execute(_wal_text("PRAGMA wal_autocheckpoint=1000"))
        import logging
        logging.getLogger("database").info("[DB] SQLite WAL mode enabled, busy_timeout=5s, synchronous=NORMAL")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Jul 1, 2026 — one-time cleanup: purge retired phantom-flip sources (idempotent). Only the
    # allowlisted phantoms (LONG_UNMATCHED_ONLY + MOMENTUM_SHORT_W1_REGIME) are collected/displayed
    # now; delete the historical rows of the retired sources so the DB matches the display. Runs every
    # boot but only touches rows once (nothing left to delete after the first run).
    async with engine.begin() as conn:
        from sqlalchemy import text as _pf_text, inspect as _pf_inspect
        def _has_pf(connection):
            return 'phantom_flips' in _pf_inspect(connection).get_table_names()
        try:
            if await conn.run_sync(_has_pf):
                # Jul 5 — REBUILT after the PASS-phantom loss (operator invariant: phantoms die
                # ONLY on /api/reset, NEVER on a redeploy). The old "DELETE ... NOT IN allowlist"
                # was fail-DANGEROUS: any source added to the engine but not to the hardcoded copy
                # was executed on the next boot (Jul-5 incident: 4 PASS phantoms). Now we delete
                # ONLY sources explicitly listed in models.PHANTOM_RETIRED_SOURCES — an unknown or
                # newly-added source ALWAYS survives a deploy, even if every other registry is
                # forgotten. Fail-safe by construction.
                from models import PHANTOM_RETIRED_SOURCES as _pf_retired
                _pf_in = ", ".join(f"'{s}'" for s in _pf_retired)  # trusted literals from models.py
                _res = await conn.execute(_pf_text(
                    f"DELETE FROM phantom_flips WHERE source_filter IN ({_pf_in})"))
                if getattr(_res, 'rowcount', 0):
                    import logging
                    logging.getLogger("database").info(f"[DB] purged {_res.rowcount} retired phantom_flip rows")
        except Exception as _e:
            import logging
            logging.getLogger("database").warning(f"[DB] phantom_flip cleanup skipped: {_e}")

    # Auto-migrate: add new columns to existing tables if missing
    async with engine.begin() as conn:
        from sqlalchemy import text, inspect as sa_inspect
        
        def _migrate(connection):
            inspector = sa_inspect(connection)
            if 'orders' in inspector.get_table_names():
                columns = [c['name'] for c in inspector.get_columns('orders')]
                if 'code_version' not in columns:   # 🗄 (DECISION_LOG 436) the code fingerprint at insert
                    connection.execute(text("ALTER TABLE orders ADD COLUMN code_version VARCHAR(16)"))
                if 'entry_gap' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_gap FLOAT"))
                if 'entry_br_door_age_min' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_br_door_age_min FLOAT"))
                if 'adx_surge_open' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN adx_surge_open BOOLEAN"))
                if 'cell_demux_reason' not in columns:   # 🏷 Oct-6 (DECISION_LOG 224)
                    connection.execute(text("ALTER TABLE orders ADD COLUMN cell_demux_reason VARCHAR(32)"))
                for _sg_col, _sg_type in (('entry_surge_btc_move_pct', 'FLOAT'), ('entry_surge_pair_move_pct', 'FLOAT'),
                                          ('entry_surge_trigger_at', 'DATETIME'), ('entry_surge_gvol', 'FLOAT')):   # ⚡ Sep-30 SURGE sleeves
                    if _sg_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_sg_col} {_sg_type}"))
                for _fz_col, _fz_type in (('entry_frenzy_spike_at', 'DATETIME'), ('entry_frenzy_hours', 'FLOAT'), ('entry_frenzy_vwap', 'FLOAT'),
                                          ('entry_frenzy_vs_vwap_pct', 'FLOAT'), ('entry_frenzy_vol_mult', 'FLOAT'), ('entry_frenzy_run_pct', 'FLOAT'),
                                          ('entry_frenzy_stop_atr', 'FLOAT'), ('entry_frenzy_bar_ret_pct', 'FLOAT'), ('entry_frenzy_di_spread', 'FLOAT'), ('entry_frenzy_adx_delta', 'FLOAT'), ('entry_frenzy_vol_trend', 'FLOAT'), ('entry_frenzy_gvol', 'FLOAT'), ('entry_frenzy_above_share', 'FLOAT'), ('entry_frenzy_above_streak', 'INTEGER'), ('entry_frenzy_catchup', 'BOOLEAN'), ('entry_frenzy_catchup_bars', 'INTEGER'), ('entry_frenzy_catchup_move_pct', 'FLOAT'), ('entry_frenzy_willy_trigger', 'VARCHAR(2)'), ('entry_frenzy_willy_wait_bars', 'INTEGER'), ('entry_frenzy_willy_nomiss', 'BOOLEAN'), ('entry_vol_mcap_ratio', 'FLOAT'),
                                          ('exit_override_at', 'DATETIME'), ('exit_override_prev', 'VARCHAR(40)')):   # 🔥 Oct-2 FRENZY sleeve · ✎ exit override
                    if _fz_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_fz_col} {_fz_type}"))
                from services.orderbook_stats import OB_FIELDS as _OBF   # 📖 Oct-3 order-book stamps on manual clicks
                for _obc in _OBF:
                    if f"manual_ob_{_obc}" not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN manual_ob_{_obc} FLOAT"))
                if 'entry_mcap_usd' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_mcap_usd FLOAT"))
                if 'entry_cmc_rank' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_cmc_rank INTEGER"))
                for _zc in ('entry_btc_ema50_100_gap_pct', 'entry_eth_5m_ret1_pct', 'entry_btc_1d_ret_pct', 'entry_pair_1h_ema20_200_gap_pct',   # 🧭 Sep-29 zone stamps
                            'entry_pair_1d_ndi', 'entry_btc_4h_ema50_200_gap_pct',   # 🪤 Sep-29 fade laggard readings
                            'entry_gap_5_20_signed_pct', 'entry_gap_5_20_prev_signed_pct', 'entry_gap_5_8_signed_pct'):   # 📐 Sep-29 signed gaps
                    if _zc not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_zc} FLOAT"))
                for _mc, _mt in (('manual_exit_mode', 'VARCHAR(12)'), ('manual_note', 'VARCHAR(200)'), ('manual_block_reason', 'VARCHAR(60)'),
                                 ('manual_setup_rating', 'VARCHAR(15)'), ('manual_setup_side', 'VARCHAR(10)'),
                                 ('manual_pair_rsi', 'FLOAT'), ('manual_pair_adx', 'FLOAT'), ('manual_gap_5_20', 'FLOAT'), ('manual_gap_5_8', 'FLOAT'),
                                 ('manual_gap_8_13', 'FLOAT'), ('manual_px_vs_ema5', 'FLOAT')):   # 🖐 Sep-29 MANUAL sleeve
                    if _mc not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_mc} {_mt}"))
                if 'entry_br_bull_pct_top10' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_br_bull_pct_top10 FLOAT"))
                if 'entry_br_bear_pct_top10' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_br_bear_pct_top10 FLOAT"))
                if 'entry_br_top10_n' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_br_top10_n INTEGER"))
                for _ad_col, _ad_type in (('manual_add_count', 'INTEGER'), ('manual_add_investment', 'FLOAT'), ('manual_added_at', 'DATETIME')):   # ➕ (DECISION_LOG 324) add to position
                    if _ad_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_ad_col} {_ad_type}"))
                for _im_col, _im_type in (('imported_at', 'DATETIME'), ('import_source', 'VARCHAR(20)')):   # 📥 (DECISION_LOG 328) import from Binance
                    if _im_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_im_col} {_im_type}"))
                for _ns_col, _ns_type in (('manual_emergency_stop_pct', 'FLOAT'), ('manual_block_bot', 'BOOLEAN')):   # 🖐 / 📥 (DECISION_LOG 343) No stop · ⛔ block
                    if _ns_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_ns_col} {_ns_type}"))
                for _ap_col, _ap_type in (('app_trade_key', 'VARCHAR(64)'), ('app_fee_estimated', 'BOOLEAN'), ('app_fills', 'INTEGER')):   # 🧾 (DECISION_LOG 329) Binance-app trades
                    if _ap_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_ap_col} {_ap_type}"))
                if 'backstop_algo_id' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN backstop_algo_id VARCHAR(30)"))
                if 'backstop_pct' not in columns:   # 🛡 (DECISION_LOG 292) per-order backstop record
                    connection.execute(text("ALTER TABLE orders ADD COLUMN backstop_pct FLOAT"))
                if 'backstop_trigger_price' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN backstop_trigger_price FLOAT"))
                if 'entry_book_drift_pct' not in columns:   # 📏 (DECISION_LOG 295) execution-quality shadow
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_book_drift_pct FLOAT"))
                if 'entry_book_spread_pct' not in columns:   # 📏 (DECISION_LOG 295) execution-quality shadow
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_book_spread_pct FLOAT"))
                if 'entry_fill_vs_book_pct' not in columns:   # 📏 (DECISION_LOG 295) execution-quality shadow
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_fill_vs_book_pct FLOAT"))
                if 'entry_order_lag_s' not in columns:   # 📏 (DECISION_LOG 295) execution-quality shadow
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_order_lag_s FLOAT"))
                if 'entry_depth_fillable_usd' not in columns:   # 📖 (DECISION_LOG 551) entry depth guard
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_depth_fillable_usd FLOAT"))
                if 'entry_depth_shrunk_from' not in columns:   # 📖 (DECISION_LOG 551) entry depth guard
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_depth_shrunk_from FLOAT"))
                if 'entry_depth_exit_fillable_usd' not in columns:   # 📖↔ (DECISION_LOG 565) the exit side of the book at entry
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_depth_exit_fillable_usd FLOAT"))
                if 'entry_cap_price' not in columns:   # 📖🧢 (DECISION_LOG 553) capped entry
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_cap_price FLOAT"))
                if 'entry_cap_fill_frac' not in columns:   # 📖🧢 (DECISION_LOG 553) capped entry
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_cap_fill_frac FLOAT"))
                if 'entry_cap_immediate_frac' not in columns:   # 📖🧢 (DECISION_LOG 553) capped entry
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_cap_immediate_frac FLOAT"))
                if 'entry_depth_walk_pct' not in columns:   # 📖📐 (DECISION_LOG 584) impact-capped depth sizing
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_depth_walk_pct FLOAT"))
                if 'entry_depth_mode' not in columns:   # 📖📐 (DECISION_LOG 584) impact-capped depth sizing
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_depth_mode VARCHAR(8)"))
                for _c584, _t584 in (('entry_cap_planned_usd', 'FLOAT'), ('entry_cap_entry_side_usd', 'FLOAT'), ('entry_cap_exit_side_usd', 'FLOAT'),
                                     ('entry_cap_binding_side', 'VARCHAR(5)'), ('entry_cap_final_usd', 'FLOAT'), ('entry_cap_frac', 'FLOAT'),
                                     ('entry_book_usd_02', 'FLOAT'), ('entry_book_usd_05', 'FLOAT'), ('entry_book_usd_1', 'FLOAT'),
                                     ('entry_book_exit_usd_02', 'FLOAT'), ('entry_book_exit_usd_05', 'FLOAT'), ('entry_book_exit_usd_1', 'FLOAT'),
                                     ('entry_book_bands_levels', 'INTEGER')):
                    if _c584 not in columns:   # 📖📊 (DECISION_LOG 584) capacity stamps
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_c584} {_t584}"))
                if 'shadow_rtp_price' not in columns:   # 📏 (DECISION_LOG 295) execution-quality shadow
                    connection.execute(text("ALTER TABLE orders ADD COLUMN shadow_rtp_price FLOAT"))
                if 'shadow_rtp_filled' not in columns:   # 📏 (DECISION_LOG 295) execution-quality shadow
                    connection.execute(text("ALTER TABLE orders ADD COLUMN shadow_rtp_filled BOOLEAN"))
                if 'shadow_rtp_pnl_pct' not in columns:   # 📏 (DECISION_LOG 295) execution-quality shadow
                    connection.execute(text("ALTER TABLE orders ADD COLUMN shadow_rtp_pnl_pct FLOAT"))
                if 'resting_tp_price' not in columns:   # 🎯 (DECISION_LOG 296) resting take-profit
                    connection.execute(text("ALTER TABLE orders ADD COLUMN resting_tp_price FLOAT"))
                if 'resting_tp_filled_qty' not in columns:   # 🎯 (DECISION_LOG 296) resting take-profit
                    connection.execute(text("ALTER TABLE orders ADD COLUMN resting_tp_filled_qty FLOAT"))
                if 'momentum_long_ref_leverage' not in columns:   # ⚖️ (DECISION_LOG 298) momentum-long paired leverage
                    connection.execute(text("ALTER TABLE orders ADD COLUMN momentum_long_ref_leverage FLOAT"))
                if 'frenzy_lite_tp_used' not in columns:   # 🎯 (DECISION_LOG 301) LITE C stored take profit
                    connection.execute(text("ALTER TABLE orders ADD COLUMN frenzy_lite_tp_used FLOAT"))
                if 'lite_c_zone' not in columns:   # 🎯 (DECISION_LOG 301) LITE C zone flag
                    connection.execute(text("ALTER TABLE orders ADD COLUMN lite_c_zone BOOLEAN"))
                for _wv_col, _wv_type in (('entry_frenzy_willy_spike_high', 'FLOAT'), ('frenzy_willy_tp_target_pct', 'FLOAT'),
                                          ('entry_frenzy_willy_dip_pct', 'FLOAT'),   # 🧱 (DECISION_LOG 594) the HT near-high dip judged at entry
                                          ('entry_frenzy_pre_vol15_dec', 'FLOAT'), ('entry_frenzy_cloc15', 'FLOAT'),   # 💥 (DECISION_LOG 619) HT burst-rejection inputs
                                          ('entry_frenzy_burst_read_ms', 'INTEGER'),   # 💥 (619) the decision-time 1m read latency
                                          ('entry_ht_premium_pct', 'FLOAT'), ('entry_ht_premium_read_ms', 'INTEGER'),   # 🫧 (DECISION_LOG 804) HT premium-gap read
                                          ('entry_ht_btc_adx1h', 'FLOAT'), ('entry_ht_rng24h_pct', 'FLOAT'),   # 🌫 (DECISION_LOG 850) HT flat-quiet inputs
                                          ('willy_floor_armed_at', 'DATETIME'),
                                          ('entry_willy_ht_size_frac', 'FLOAT'),
                                          ('frenzy_willy_runner_k', 'FLOAT'),
                                          ('distribution_trail_k', 'FLOAT'),   # 🪢 (DECISION_LOG 792) DIST trail k (NULL = Exit B)
                                          ('flip_fan_tp_pct', 'FLOAT'),
                                          ('size_adopted_at', 'DATETIME'), ('size_adopted_from_qty', 'FLOAT'),
                                          ('resting_tp_pinned_price', 'FLOAT'),
                                          ('partial_realized_pnl_usd', 'FLOAT'), ('partial_fee_usd', 'FLOAT'), ('partial_closed_qty', 'FLOAT'),
                                          ('liquidated_qty', 'FLOAT'), ('partial_unpriced_qty', 'FLOAT'), ('partial_priced_until_ms', 'BIGINT'),
                                          ('partial_close_note', 'VARCHAR(200)')):   # 💥 (DECISION_LOG 574) realised part of an adopted reduction   # 📐 (DECISION_LOG 572) size adopted from Binance   # 🎯 (DECISION_LOG 563) FAN flip fixed TP   # 🎲² (DECISION_LOG 356) WILLY exit V2 · 📈 (365) HT size stamp · 🏃 (541) WILLY runner k
                    if _wv_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_wv_col} {_wv_type}"))
                for _ac_col in ('entry_alt_corr24', 'entry_alt_beta24'):   # 📈 (DECISION_LOG 383) alt-correlation regime stamp (observe-only)
                    if _ac_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_ac_col} FLOAT"))
                for _mb_col, _mb_type in (('entry_mkt_up4h_pct', 'FLOAT'), ('entry_mkt_up4h_n', 'INTEGER')):   # 🌡 (DECISION_LOG 489) Market-hot (top-100 up over 4 h) stamp
                    if _mb_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_mb_col} {_mb_type}"))
                for _fb_col in ('entry_flatbase_flat14_pct', 'entry_flatbase_flat_cov_pct', 'entry_flatbase_off_peak_pct',
                                'entry_flatbase_peak_age_h', 'entry_flatbase_base_vol_pct'):   # 🩳 (DECISION_LOG 348) FLATBASE_SHORT stamps · ⏱ (401) hours since the peak · 🤫 (654) base daily vol
                    if _fb_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_fb_col} FLOAT"))
                for _ex_col in ('entry_exh_rsi_prev', 'entry_exh_rsi', 'entry_exh_vol_decay', 'entry_exh_spot_share_chg', 'entry_exh_atr_pct',
                                'entry_exh_tp_pct', 'entry_exh_sl_pct', 'entry_exh_decision_price', 'entry_exh_model_slip_pct',
                                'entry_exh_q5_usd', 'entry_exh_oi_usd', 'entry_exh_oi_vol', 'entry_exh_ret_1h_pct',
                                'entry_frenzy_pre_vol15_vs60'):   # 🪫 (DECISION_LOG 578) EXHAUSTION_SHORT stamps (its exit reads tp / sl) · 🧯 (582) OI · 📉📊 (596) observe stamps
                    if _ex_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_ex_col} FLOAT"))
                if 'entry_enc_kind' not in columns:   # 🔁💰 (DECISION_LOG 677) ENCORE_LONG
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_enc_kind VARCHAR(8)"))
                if 'encore_oi_shadow_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN encore_oi_shadow_at DATETIME"))
                for _en_col in ('entry_enc_ht_price', 'entry_enc_touch_min', 'entry_enc_up_pct', 'entry_enc_vol24_usd', 'entry_enc_taker24', 'entry_enc_vol24_7d',
                                'entry_enc_atr1h', 'entry_enc_decision_price', 'encore_atr1h', 'encore_oi_shadow_pnl'):
                    if _en_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_en_col} FLOAT"))
                if 'entry_ens_base' not in columns:   # 🔁🩳 (DECISION_LOG 870) ENCORE_SHORT
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_ens_base VARCHAR(2)"))
                for _ens_col in ('entry_ens_exh_price', 'entry_ens_down_pct', 'entry_ens_touch_min', 'entry_ens_a_range_pct', 'entry_ens_a_above_pct', 'entry_ens_b_range_pct',
                                 'entry_ens_b_above_pct', 'entry_ens_pump_h', 'entry_ens_btc4h_pct', 'entry_ens_vol24_usd'):
                    if _ens_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_ens_col} FLOAT"))
                for _nsp_col in ('entry_nospot_gla', 'entry_nospot_gla_chg1h', 'entry_nospot_gla_ts_lag_s'):   # 🚫🔭 (DECISION_LOG 727) NOSPOT_SHORT's crowd read
                    if _nsp_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_nsp_col} FLOAT"))
                if 'entry_exh_btc_funding' not in columns:   # 🫂 (DECISION_LOG 694) EXH_CROWDED_SHORTS input
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_exh_btc_funding FLOAT"))
                for _e2_col in ('entry_exh_runup3h_pct', 'entry_exh_high_age_h', 'entry_exh_btc_rally', 'entry_exh_acct_chg30',
                                'entry_exh_bear_chg60', 'entry_exh_btc_ret4h', 'entry_exh_btc_atr1h'):   # 🔄 (868) EXH_REVERSAL · 🕯 (DECISION_LOG 747) EXH_E2 inputs · 🐂 (865) EXH_RALLY
                    if _e2_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_e2_col} FLOAT"))
                for _mc_col in ('entry_mkt_crash', 'entry_mkt_crash_btc_off24_pct', 'entry_mkt_crash_eth_off24_pct', 'entry_mkt_crash_vol_ratio'):   # 🌋 (DECISION_LOG 693)
                    if _mc_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_mc_col} FLOAT"))
                if 'entry_exh_universe' not in columns:   # 🌐 (DECISION_LOG 585) the episode universe (FRENZY · WIDE)
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_exh_universe VARCHAR(8)"))
                if 'entry_exh_spot_symbol' not in columns:   # 🔤 (DECISION_LOG 589) the spot symbol read (1000PEPEUSDT → PEPEUSDT)
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_exh_spot_symbol VARCHAR(30)"))
                for _ds_col in ('entry_dist_bar_ret_pct', 'entry_dist_vsw_mult', 'entry_dist_pos_ratio', 'entry_dist_pos_chg_4h', 'entry_dist_atr_pct',
                                'entry_dist_tp_pct', 'entry_dist_sl_pct', 'entry_dist_decision_price', 'entry_dist_q5_usd',
                                'entry_dist_model_slip_pct', 'entry_dist_rsi1h', 'entry_dist_di_diff1h',
                                'entry_dist_gap15', 'entry_dist_floor24', 'entry_dist_btc_adx1h', 'entry_dist_eth_ret24h', 'entry_dist_pos_lag_min', 'entry_dist_pos_span_min'):   # 📉 (DECISION_LOG 586) DISTRIBUTION_SHORT stamps (its exit reads tp / sl; rsi1h / di_diff1h / gap15 observe-only)
                    if _ds_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_ds_col} FLOAT"))
                for _lr_col in ('entry_frenzy_retry_wait_min', 'entry_frenzy_retry_green_ret', 'entry_frenzy_stop_pct'):   # 🔁 (DECISION_LOG 316) FRENZY_LITE_RETRY stamps · 🛑 (317) stop at entry
                    if _lr_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_lr_col} FLOAT"))
                from services.touch_snapshot import TOUCH_LEVELS as _TL, TOUCH_FIELDS as _TF   # 🛑👁 (DECISION_LOG 317) touch snapshots
                for _tc, _tt in ([('entry_btc_price', 'FLOAT')] + [(f"touch{_lv}_{_f}", {'at': 'DATETIME', 'recovered_tp': 'BOOLEAN'}.get(_f, 'FLOAT'))
                                                                   for _lv in _TL for _f in _TF]):
                    if _tc not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_tc} {_tt}"))
                if 'entry_rsi' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_rsi FLOAT"))
                if 'trough_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN trough_pnl FLOAT DEFAULT 0.0"))
                if 'no_expansion_last_check' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN no_expansion_last_check DATETIME"))
                if 'entry_adx' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_adx FLOAT"))
                if 'entry_macro_trend' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_macro_trend VARCHAR(10)"))
                if 'entry_ema_gap_5_8' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_ema_gap_5_8 FLOAT"))
                if 'entry_ema_gap_8_13' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_ema_gap_8_13 FLOAT"))
                if 'peak_ema5_gap' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN peak_ema5_gap FLOAT DEFAULT 0.0"))
                if 'peak_ema5_dist_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN peak_ema5_dist_pct FLOAT"))
                if 'peak_ema5_slope_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN peak_ema5_slope_pct FLOAT"))
                if 'entry_ema5_stretch' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_ema5_stretch FLOAT"))
                if 'entry_order_type' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_order_type VARCHAR(15) DEFAULT 'TAKER'"))
                if 'exit_order_type' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN exit_order_type VARCHAR(15) DEFAULT 'TAKER'"))
                if 'entry_ema20_slope' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_ema20_slope FLOAT"))
                if 'entry_btc_ema20_slope' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_ema20_slope FLOAT"))
                if 'post_exit_peak_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_peak_pnl FLOAT"))
                if 'post_exit_trough_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_trough_pnl FLOAT"))
                if 'post_exit_peak_minutes' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_peak_minutes FLOAT"))
                if 'post_exit_trough_minutes' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_trough_minutes FLOAT"))
                if 'post_exit_signal_lost_minutes' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_signal_lost_minutes FLOAT"))
                if 'post_exit_pnl_at_signal_lost' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_pnl_at_signal_lost FLOAT"))
                if 'post_exit_final_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_final_pnl FLOAT"))
                if 'post_exit_peak_before_signal_lost' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_peak_before_signal_lost FLOAT"))
                if 'signal_active_at_close' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN signal_active_at_close BOOLEAN"))
                if 'post_exit_rsi_exit_minutes' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_rsi_exit_minutes FLOAT"))
                if 'post_exit_rsi_exit_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_rsi_exit_pnl FLOAT"))
                if 'post_exit_rsi3_exit_minutes' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_rsi3_exit_minutes FLOAT"))
                if 'post_exit_rsi3_exit_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_rsi3_exit_pnl FLOAT"))
                if 'post_exit_ema13_cross_minutes' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_ema13_cross_minutes FLOAT"))
                if 'post_exit_ema13_cross_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_ema13_cross_pnl FLOAT"))
                # May 23: post-exit regime-flip tracker
                if 'post_exit_regime_flip_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_regime_flip_at DATETIME"))
                if 'post_exit_regime_flip_pnl_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_regime_flip_pnl_pct FLOAT"))
                if 'post_arm_min_pnl_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_arm_min_pnl_pct FLOAT"))
                if 'post_arm_min_pnl_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_arm_min_pnl_at DATETIME"))
                if 'first_rsi2_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN first_rsi2_pnl FLOAT"))
                if 'first_rsi2_minutes' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN first_rsi2_minutes FLOAT"))
                if 'first_rsi3_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN first_rsi3_pnl FLOAT"))
                if 'first_rsi3_minutes' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN first_rsi3_minutes FLOAT"))
                if 'entry_adx_prev' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_adx_prev FLOAT"))
                if 'post_exit_signal_regained_minutes' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_signal_regained_minutes FLOAT"))
                if 'post_exit_pnl_at_signal_regained' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_pnl_at_signal_regained FLOAT"))
                if 'post_exit_floor_before_signal_regain' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_floor_before_signal_regain FLOAT"))
                # May 12 LATE PM: time-bucketed post-exit P&L snapshots
                if 'post_exit_pnl_at_1min' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_pnl_at_1min FLOAT"))
                if 'post_exit_pnl_at_2min' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_pnl_at_2min FLOAT"))
                if 'post_exit_pnl_at_5min' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_pnl_at_5min FLOAT"))
                if 'post_exit_pnl_at_15min' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_pnl_at_15min FLOAT"))
                if 'post_exit_pnl_at_30min' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_pnl_at_30min FLOAT"))
                if 'phantom_be_l1_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_be_l1_triggered_at DATETIME"))
                if 'phantom_be_l1_would_exit_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_be_l1_would_exit_pnl FLOAT"))
                if 'phantom_be_l2_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_be_l2_triggered_at DATETIME"))
                if 'phantom_be_l2_would_exit_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_be_l2_would_exit_pnl FLOAT"))
                if 'phantom_regime_change_exit_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_regime_change_exit_triggered_at DATETIME"))
                if 'phantom_regime_change_exit_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_regime_change_exit_pnl FLOAT"))
                if 'phantom_tick_a_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_a_triggered_at DATETIME"))
                if 'phantom_tick_a_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_a_pnl FLOAT"))
                if 'phantom_tick_b_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_b_triggered_at DATETIME"))
                if 'phantom_tick_b_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_b_pnl FLOAT"))
                if 'phantom_tick_c_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_c_triggered_at DATETIME"))
                if 'phantom_tick_c_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_c_pnl FLOAT"))
                if 'entry_btc_rsi' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_rsi FLOAT"))
                if 'phantom_tick_d_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_d_triggered_at DATETIME"))
                if 'phantom_tick_d_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_d_pnl FLOAT"))
                if 'phantom_tick_e_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_e_triggered_at DATETIME"))
                if 'phantom_tick_e_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_e_pnl FLOAT"))
                if 'phantom_tick_f_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_f_triggered_at DATETIME"))
                if 'phantom_tick_f_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_f_pnl FLOAT"))
                if 'phantom_tick_g_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_g_triggered_at DATETIME"))
                if 'phantom_tick_g_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_tick_g_pnl FLOAT"))
                if 'exit_price_vs_ema5_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN exit_price_vs_ema5_pct FLOAT"))
                if 'exit_ema5_slope_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN exit_ema5_slope_pct FLOAT"))
                if 'exit_ema5_crossed' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN exit_ema5_crossed BOOLEAN"))
                if 'entry_btc_rsi_prev' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_rsi_prev FLOAT"))
                # May 15: pair RSI prev for Pair RSI Direction analytics
                if 'entry_rsi_prev' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_rsi_prev FLOAT"))
                # May 15: BTC RSI 6 candles prior (~30min) for sustained-momentum analytics
                if 'entry_btc_rsi_prev6' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_rsi_prev6 FLOAT"))
                # May 15 PM: BTC Volatility Regime + BTC 1h RSI Direction
                if 'entry_btc_atr_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_atr_pct FLOAT"))
                if 'entry_btc_rsi_1h' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_rsi_1h FLOAT"))
                if 'entry_btc_rsi_1h_prev' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_rsi_1h_prev FLOAT"))
                # May 19, 2026 — Pattern C Tracker (observation-only, 4 patterns × 2 directions)
                if 'entry_pattern_c1_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_c1_match BOOLEAN"))
                if 'entry_pattern_c2_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_c2_match BOOLEAN"))
                if 'entry_pattern_c3_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_c3_match BOOLEAN"))
                if 'entry_pattern_c4_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_c4_match BOOLEAN"))
                if 'entry_pattern_c5_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_c5_match BOOLEAN"))
                if 'entry_pattern_c6_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_c6_match BOOLEAN"))
                if 'entry_pattern_c7_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_c7_match BOOLEAN"))
                if 'entry_pattern_c8_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_c8_match BOOLEAN"))
                if 'entry_pattern_c9_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_c9_match BOOLEAN"))
                if 'entry_pattern_c_any_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_c_any_match BOOLEAN"))
                # May 21: Pattern W computed at entry (lifted from main.py post-hoc helper).
                if 'entry_pattern_w1_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_w1_match BOOLEAN"))
                if 'entry_pattern_w2_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_w2_match BOOLEAN"))
                if 'entry_pattern_w3_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_w3_match BOOLEAN"))
                if 'entry_pattern_w4_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_w4_match BOOLEAN"))
                if 'entry_pattern_w5_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_w5_match BOOLEAN"))
                if 'entry_pattern_w6_match' not in columns:
                    # May 21 (late) — W6 added: BTC ADX 22-26 + Pair Gap ≤+0.20% (LONG) / BTC ADX ≥32 (SHORT)
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_w6_match BOOLEAN"))
                if 'entry_pattern_w_any_match' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pattern_w_any_match BOOLEAN"))
                # May 21: Pattern Cell Ship rule per-trade attribution + override exits.
                if 'pattern_cell_source' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN pattern_cell_source VARCHAR(60)"))
                if 'pattern_fixed_tp_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN pattern_fixed_tp_pct FLOAT"))
                if 'pattern_fixed_sl_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN pattern_fixed_sl_pct FLOAT"))
                if 'peak_reached_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN peak_reached_at DATETIME"))
                if 'trough_reached_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN trough_reached_at DATETIME"))
                if 'trough_ema5_dist_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN trough_ema5_dist_pct FLOAT"))
                if 'ema5_went_negative' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN ema5_went_negative VARCHAR(20)"))
                if 'entry_price_vs_ema5_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_price_vs_ema5_pct FLOAT"))
                if 'signal_lost_flagged' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN signal_lost_flagged BOOLEAN DEFAULT 0"))
                if 'signal_lost_flag_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN signal_lost_flag_pnl FLOAT"))
                if 'signal_lost_flagged_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN signal_lost_flagged_at DATETIME"))
                if 'regime_neutral_hit_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN regime_neutral_hit_at DATETIME"))
                if 'regime_neutral_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN regime_neutral_pnl FLOAT"))
                if 'regime_comeback_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN regime_comeback_at DATETIME"))
                if 'regime_comeback_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN regime_comeback_pnl FLOAT"))
                if 'regime_opposite_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN regime_opposite_at DATETIME"))
                if 'regime_opposite_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN regime_opposite_pnl FLOAT"))
                if 'entry_global_volume_ratio' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_global_volume_ratio FLOAT"))
                if 'entry_pair_volume_ratio' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pair_volume_ratio FLOAT"))
                if 'entry_bull_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_bull_pct FLOAT"))
                if 'entry_bear_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_bear_pct FLOAT"))
                if 'entry_range_position' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_range_position FLOAT"))
                if 'entry_adx_delta' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_adx_delta FLOAT"))
                if 'entry_quality_score' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_quality_score FLOAT"))
                if 'entry_btc_regime' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_regime VARCHAR(20)"))
                if 'exit_btc_regime' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN exit_btc_regime VARCHAR(20)"))
                if 'exit_slippage_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN exit_slippage_pct FLOAT"))
                if 'fl1_origin' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN fl1_origin VARCHAR(20)"))
                if 'fl2_flagged' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN fl2_flagged BOOLEAN DEFAULT 0"))
                if 'fl2_flagged_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN fl2_flagged_at DATETIME"))
                if 'fl2_flag_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN fl2_flag_pnl FLOAT"))
                if 'closing_in_progress' not in columns:
                    # Reconciler race guard (Apr 16 — SUIUSDT incident).  Set to
                    # True by the bot before initiating a close on Binance; the
                    # monitor reconciler honours the flag to avoid overwriting
                    # in-flight bot closes with EXTERNAL_CLOSE.
                    connection.execute(text("ALTER TABLE orders ADD COLUMN closing_in_progress BOOLEAN NOT NULL DEFAULT 0"))
                if 'close_initiated_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN close_initiated_at DATETIME"))
                if 'protective_sl_order_id' not in columns:
                    # Broker-side protective stops (Apr 17 — system-down insurance).
                    # Binance order IDs for the STOP_MARKET + TAKE_PROFIT_MARKET
                    # reduceOnly orders placed at position open.  Fire only if
                    # bot's own exits don't run.
                    connection.execute(text("ALTER TABLE orders ADD COLUMN protective_sl_order_id VARCHAR(50)"))
                if 'protective_tp_order_id' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN protective_tp_order_id VARCHAR(50)"))

                # Premium Multiplier (May 4, 2026) — Phase 3 Position Multiplier per CLAUDE.md May 3.
                # Tracks which RSI×ADX cell rule fired and what multiplier was applied.
                # cell_multiplier_capped flags trades where balance forced sub-target investment.
                if 'cell_multiplier' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN cell_multiplier FLOAT NOT NULL DEFAULT 1.0"))
                if 'cell_lev_multiplier' not in columns:
                    # May 21: leverage-side multiplier — added when "both" apply mode shipped.
                    connection.execute(text("ALTER TABLE orders ADD COLUMN cell_lev_multiplier FLOAT NOT NULL DEFAULT 1.0"))
                if 'cell_multiplier_source' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN cell_multiplier_source VARCHAR(40)"))
                if 'cell_multiplier_capped' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN cell_multiplier_capped BOOLEAN NOT NULL DEFAULT 0"))
                # EMA13 strict-mode tracking (May 8): pnl% at first hold
                if 'ema13_strict_held_pnl_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN ema13_strict_held_pnl_pct FLOAT"))
                # Post-exit tracking running state (May 8): persisted continuously
                # so a bot restart mid-window doesn't reset captured peak/trough.
                if 'post_exit_running_high' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_running_high FLOAT"))
                if 'post_exit_running_low' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_running_low FLOAT"))
                if 'post_exit_running_peak_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_running_peak_at DATETIME"))
                if 'post_exit_running_trough_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN post_exit_running_trough_at DATETIME"))
                # Trailing pullback confirmation tracking (May 9)
                if 'trailing_first_pullback_pnl_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN trailing_first_pullback_pnl_pct FLOAT"))
                if 'trailing_pullback_resets' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN trailing_pullback_resets INTEGER DEFAULT 0"))
                if 'trailing_confirmed_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN trailing_confirmed_at DATETIME"))
                # Regime stability instrumentation (May 5)
                if 'entry_btc_regime_started_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_regime_started_at DATETIME"))
                # BTC Trend Filter diagnostic (May 5)
                if 'entry_btc_trend_gap_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_trend_gap_pct FLOAT"))

                # Exploration Analytics (Apr 28) — observation-only fields for next-batch analysis.
                if 'entry_pos_di' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pos_di FLOAT"))
                if 'entry_neg_di' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_neg_di FLOAT"))
                if 'entry_atr_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_atr_pct FLOAT"))
                if 'entry_ema50_slope' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_ema50_slope FLOAT"))
                if 'entry_funding_rate' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_funding_rate FLOAT"))
                if 'entry_pair_ema20_ema50_gap_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pair_ema20_ema50_gap_pct FLOAT"))
                if 'entry_dist_from_ema13_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_dist_from_ema13_pct FLOAT"))
                if 'entry_btc_dist_from_ema13_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_dist_from_ema13_pct FLOAT"))
                # May 14: BTC 1h EMA20 slope at entry (higher-TF discriminator candidate)
                if 'entry_btc_1h_slope' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_1h_slope FLOAT"))
                # May 14: Phantom BE @ 0.20/0.05 (aggressive observation tracker)
                if 'phantom_be_aggr_triggered_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_be_aggr_triggered_at DATETIME"))
                if 'phantom_be_aggr_would_exit_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_be_aggr_would_exit_pnl FLOAT"))
                if 'entry_pair_volume_24h_usd' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pair_volume_24h_usd FLOAT"))
                if 'entry_pair_rank' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pair_rank INTEGER"))
                if 'entry_pair_age_days' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pair_age_days FLOAT"))
                if 'entry_pair_alpha' not in columns:   # 🅰️ Nov-4 (DECISION_LOG 464): coin tagged Binance "Alpha" at entry
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_pair_alpha BOOLEAN"))
                # Jul 27 spike full ship: option-D L2 state columns
                if 'spike_rsi_max' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN spike_rsi_max FLOAT"))
                if 'spike_armed' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN spike_armed BOOLEAN DEFAULT 0"))
                # Jul 28 BE-LOCK SHADOW: per-threshold first-touch minute + post-touch trough
                if 'belock_t15_min' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN belock_t15_min FLOAT"))
                if 'belock_tr15' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN belock_tr15 FLOAT"))
                if 'belock_t20_min' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN belock_t20_min FLOAT"))
                if 'belock_tr20' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN belock_tr20 FLOAT"))
                if 'belock_t30_min' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN belock_t30_min FLOAT"))
                if 'belock_tr30' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN belock_tr30 FLOAT"))
                # ⏱ Sep-24 fade late-arm + base-stack shadow (DECISION_LOG 111)
                if 'fade_late_armed_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN fade_late_armed_at DATETIME"))
                if 'fade_late_arm_peak' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN fade_late_arm_peak FLOAT"))
                if 'fade_late_base_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN fade_late_base_pnl FLOAT"))
                if 'fade_late_base_reason' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN fade_late_base_reason VARCHAR(24)"))
                if 'fade_late_base_min' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN fade_late_base_min FLOAT"))
                # 🔂 Nov-11 Momentum Long second chance (DECISION_LOG 532)
                if 'sc_armed_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN sc_armed_at DATETIME"))
                if 'sc_base_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN sc_base_pnl FLOAT"))
                if 'sc_base_reason' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN sc_base_reason VARCHAR(24)"))
                if 'sc_high_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN sc_high_pct FLOAT"))
                if 'entry_ml_risk_open_pct' not in columns:   # 📈 (DECISION_LOG 533)
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_ml_risk_open_pct FLOAT"))
                if 'entry_ml_risk_shrunk_from' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_ml_risk_shrunk_from FLOAT"))
                if 'exit_pair_ema20_ema50_gap_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN exit_pair_ema20_ema50_gap_pct FLOAT"))
                if 'exit_btc_trend_gap_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN exit_btc_trend_gap_pct FLOAT"))
                # Phase 1 shadow tracking — counterfactual exit at price-vs-EMA cross (May 6)
                if 'first_cross_ema13_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN first_cross_ema13_at DATETIME"))
                if 'first_cross_ema13_pnl_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN first_cross_ema13_pnl_pct FLOAT"))
                if 'confirmed_cross_ema13_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN confirmed_cross_ema13_at DATETIME"))
                if 'confirmed_cross_ema13_pnl_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN confirmed_cross_ema13_pnl_pct FLOAT"))
                if 'first_cross_ema20_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN first_cross_ema20_at DATETIME"))
                if 'first_cross_ema20_pnl_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN first_cross_ema20_pnl_pct FLOAT"))
                if 'confirmed_cross_ema20_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN confirmed_cross_ema20_at DATETIME"))
                if 'confirmed_cross_ema20_pnl_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN confirmed_cross_ema20_pnl_pct FLOAT"))
                # ===== LEASH SHADOW START (May 30) — observation-only virtual leashes =====
                for _sc in ('shadow_tight_pnl','shadow_wide_pnl','shadow_tierA_pnl','shadow_tierB_pnl',
                            'shadow_strpk_pnl','shadow_stren_pnl','shadow_peak_stretch',
                            'shadow_tight_min','shadow_wide_min','shadow_tierA_min','shadow_tierB_min',
                            'shadow_strpk_min','shadow_stren_min',
                            'shadow_strpk04_pnl','shadow_strpk04_min','shadow_strpk03_pnl','shadow_strpk03_min',
                            'shadow_strpk_signed_pnl','shadow_strpk_signed_min',  # Jun 1: signed-stretch leash variant
                            'runner_peak_stretch',  # Jun 1: live runner stretch-trail peak tracking
                            'shadow_peak_stretch_at_close',  # Jun 16: shadow peak snapshotted at live close (sampling vs post-exit diagnostic)
                            'shadow_atr05_pnl','shadow_atr05_min',  # Jun 16: ATR-floor give-back shadows (chandelier) N=0.5/1.0/1.5
                            'shadow_atr10_pnl','shadow_atr10_min',
                            'shadow_atr15_pnl','shadow_atr15_min',
                            'shadow_cap025_pnl','shadow_cap025_min',  # Jun 17 PM: give-back-cap shadows (frac 0.25/0.35/0.50)
                            'shadow_cap035_pnl','shadow_cap035_min',
                            'shadow_cap050_pnl','shadow_cap050_min',
                            'shadow_arm035_pnl','shadow_arm035_min',  # Jul 6: arm-level shadows (arm 0.35/0.40, trail 0.25, pre-0.45 tracking)
                            'shadow_arm040_pnl','shadow_arm040_min'):
                    if _sc not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_sc} FLOAT"))
                for _sc in ('shadow_tight_reason','shadow_wide_reason','shadow_tierA_reason','shadow_tierB_reason',
                            'shadow_strpk_reason','shadow_stren_reason',
                            'shadow_strpk04_reason','shadow_strpk03_reason','shadow_strpk_signed_reason',
                            'runner_trail_bound'):  # Jun 17: lock/atr/stretch — which mechanism bound the runner-trail exit
                    if _sc not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_sc} VARCHAR(15)"))
                # ===== LEASH SHADOW END =====
                # Liquidity-aware sizing observability (Jun 2, 2026)
                if 'entry_desired_notional' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_desired_notional FLOAT"))
                if 'entry_liquidity_cap_notional' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_liquidity_cap_notional FLOAT"))
                if 'liquidity_capped' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN liquidity_capped BOOLEAN DEFAULT 0"))
                if 'entry_bracket_max_leverage' not in columns:       # 🪜 Oct-1 exchange leverage brackets
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_bracket_max_leverage FLOAT"))
                if 'entry_bracket_cap_notional' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_bracket_cap_notional FLOAT"))
                if 'bracket_capped' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN bracket_capped BOOLEAN DEFAULT 0"))
                for _bk_col in ('bracket_keep_margin_from', 'bracket_keep_notional_from'):   # 🪜📈 (535) keep the planned position
                    if _bk_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_bk_col} FLOAT"))
                for _rh_col, _rh_type in (('entry_btc_rsi_closed', 'FLOAT'), ('rh_triggered_at', 'DATETIME'), ('rh_trigger_pnl', 'FLOAT'),
                                          ('rh_btc_rsi', 'FLOAT'), ('rh_stop_level_pct', 'FLOAT'), ('rh_hard_stop_pct', 'FLOAT')):   # 🩹 Oct-2 recovery hold
                    if _rh_col not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_rh_col} {_rh_type}"))
                if 'entry_slippage_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_slippage_pct FLOAT"))
                # Aug 21 gate 57: Bull-Run Monitor readings at entry (BULLRUN_LONG fills)
                if 'entry_br_r72' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_br_r72 FLOAT"))
                if 'entry_br_above' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_br_above FLOAT"))
                if 'entry_br_eff' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_br_eff FLOAT"))
                if 'entry_br_off24h' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_br_off24h FLOAT"))
                if 'entry_br_door' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_br_door VARCHAR(8)"))
                # Sep 15 gate 60: Bear-Run Monitor readings at entry (BEARRUN_SHORT fills)
                for _bc, _bt in (('entry_bear_r24', 'FLOAT'), ('entry_bear_below24', 'FLOAT'), ('entry_bear_eff24', 'FLOAT'), ('entry_bear_off24lo', 'FLOAT'), ('entry_bear_bypass', 'VARCHAR(160)')):
                    if _bc not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_bc} {_bt}"))
                # Sep 16: BTC 24h-range position at entry (all fills)
                for _bc in ('entry_btc_off24h_pct', 'entry_btc_off24lo_pct'):
                    if _bc not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_bc} FLOAT"))
                # Sep 18: long heat block stamps (every fill)
                if 'entry_long_heat_flags' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_long_heat_flags INTEGER"))
                if 'entry_btc_off30d_high_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_off30d_high_pct FLOAT"))
                if 'entry_btc_r72_pct' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_btc_r72_pct FLOAT"))
                for _bc in ('entry_btc_eff72', 'entry_btc_above72_pct'):  # Sep 18: monitor efficiency / bars-above on every fill
                    if _bc not in columns:
                        connection.execute(text(f"ALTER TABLE orders ADD COLUMN {_bc} FLOAT"))
                if 'entry_chop_burst_prior_fill_s' not in columns:   # Oct 4 (DECISION_LOG 201): s since the last other bot fill (momentum fills)
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_chop_burst_prior_fill_s FLOAT"))
                if 'funding_fee_usd' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN funding_fee_usd FLOAT"))
                if 'funding_in_pnl' not in columns:   # 💸 (DECISION_LOG 539) funding inside pnl on rows closed from the ship on
                    connection.execute(text("ALTER TABLE orders ADD COLUMN funding_in_pnl BOOLEAN"))
                if 'funding_accrued_ms' not in columns:   # 💸 (539) the newest settlement already accrued on an open row
                    connection.execute(text("ALTER TABLE orders ADD COLUMN funding_accrued_ms BIGINT"))
                # Jun 7: phantom EMA13 cross (records would-have-exited pnl when EMA13
                # cross exit is DISABLED for that direction — observation CF).
                if 'phantom_ema13_cross_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_ema13_cross_pnl FLOAT"))
                if 'phantom_ema13_cross_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_ema13_cross_at DATETIME"))
                # Jun 8: trailing min-profit gate phantom CF
                if 'phantom_trail_suppress_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_trail_suppress_pnl FLOAT"))
                if 'phantom_trail_suppress_at' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN phantom_trail_suppress_at DATETIME"))
                # Jun 8: gap-expanding relaxation A/B cohort tag
                if 'entry_gap_expand_marginal' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_gap_expand_marginal BOOLEAN"))
                # Jun 14: Flip Entry sleeve — strategy tag (MOMENTUM vs FLIP:<SOURCE>)
                if 'entry_strategy' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN entry_strategy VARCHAR(40)"))
                # Jul 22: HARD_TP mechanism shadow (leash A / ladder B) — tick-honest CF
                if 'hard_tp_shadow_leash_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN hard_tp_shadow_leash_pnl FLOAT"))
                if 'hard_tp_shadow_leash_fired' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN hard_tp_shadow_leash_fired BOOLEAN"))
                if 'hard_tp_shadow_ladder_pnl' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN hard_tp_shadow_ladder_pnl FLOAT"))
                if 'hard_tp_shadow_ladder_fired' not in columns:
                    connection.execute(text("ALTER TABLE orders ADD COLUMN hard_tp_shadow_ladder_fired BOOLEAN"))

            # Aug 21 gate 57: monitor_periods ledger — last_update (added after the table shipped)
            if 'bot_state' in inspector.get_table_names():
                _bs_cols = [c['name'] for c in inspector.get_columns('bot_state')]
                if 'founding_allocated_usd' not in _bs_cols:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN founding_allocated_usd FLOAT DEFAULT 0"))
                if 'nav_epoch_start' not in _bs_cols:          # 📈 (DECISION_LOG 337) NAV history "fund start" epoch (display boundary)
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN nav_epoch_start VARCHAR(10)"))
                if 'nav_epoch_started_at' not in _bs_cols:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN nav_epoch_started_at DATETIME"))
                if 'nav_epoch_start_nav' not in _bs_cols:      # ⚪ (DECISION_LOG 813) NAV / share at the epoch's first snapshot
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN nav_epoch_start_nav FLOAT"))
            if 'orders' in inspector.get_table_names():   # 🔒 Oct-8 (251, round-3): the WILLY hold's per-open read (status, entry_strategy, is_paper)
                connection.execute(text("CREATE INDEX IF NOT EXISTS ix_orders_status_strategy ON orders (status, entry_strategy, is_paper)"))
                # 🧾 (DECISION_LOG 329) one row per Binance-app episode — the recorder's idempotency (SQLite: NULLs never collide)
                connection.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS ix_orders_app_trade_key ON orders (app_trade_key)"))
            if 'willy_hold_blocks' in inspector.get_table_names():   # 🔒 Oct-8 (251): the WILLY hold's refusal reason (OPEN / UNREAD)
                _wh_cols = [c['name'] for c in inspector.get_columns('willy_hold_blocks')]
                if 'reason' not in _wh_cols:
                    connection.execute(text("ALTER TABLE willy_hold_blocks ADD COLUMN reason VARCHAR(10)"))
            if 'monitor_periods' in inspector.get_table_names():
                _mp_cols = [c['name'] for c in inspector.get_columns('monitor_periods')]
                if 'last_update' not in _mp_cols:
                    connection.execute(text("ALTER TABLE monitor_periods ADD COLUMN last_update DATETIME"))
                if 'blocked_off24h' not in _mp_cols:
                    connection.execute(text("ALTER TABLE monitor_periods ADD COLUMN blocked_off24h INTEGER DEFAULT 0"))
                if 'blocked_ema13' not in _mp_cols:
                    connection.execute(text("ALTER TABLE monitor_periods ADD COLUMN blocked_ema13 INTEGER DEFAULT 0"))
                if 'blocked_pvr' not in _mp_cols:
                    connection.execute(text("ALTER TABLE monitor_periods ADD COLUMN blocked_pvr INTEGER DEFAULT 0"))
                if 'blocked_1h' not in _mp_cols:
                    connection.execute(text("ALTER TABLE monitor_periods ADD COLUMN blocked_1h INTEGER DEFAULT 0"))
                if 'blocked_breadth' not in _mp_cols:
                    connection.execute(text("ALTER TABLE monitor_periods ADD COLUMN blocked_breadth INTEGER DEFAULT 0"))
                if 'blocked_age' not in _mp_cols:
                    connection.execute(text("ALTER TABLE monitor_periods ADD COLUMN blocked_age INTEGER DEFAULT 0"))
            if 'exhaustion_signals' in inspector.get_table_names():   # 🧯 (DECISION_LOG 582) EXH_SSC_OIVOL inputs + the shadow-pricing fields
                _exs_cols = [c['name'] for c in inspector.get_columns('exhaustion_signals')]
                for _exs_c in ('oi_usd', 'oi_vol', 'model_slip_pct', 'shadow_notional_usd', 'ret_1h_pct', 'runup3h_pct', 'high_age_h'):   # 📉 (596) ret_1h_pct · 🕯 (747) EXH_E2
                    if _exs_c not in _exs_cols:
                        connection.execute(text(f"ALTER TABLE exhaustion_signals ADD COLUMN {_exs_c} FLOAT"))
            _cap584 = (('cap_action', 'VARCHAR(8)'), ('cap_mode', 'VARCHAR(8)'), ('cap_planned_usd', 'FLOAT'), ('cap_entry_side_usd', 'FLOAT'),
                       ('cap_exit_side_usd', 'FLOAT'), ('cap_binding_side', 'VARCHAR(5)'), ('cap_final_usd', 'FLOAT'), ('cap_frac', 'FLOAT'),
                       ('cap_walk_pct', 'FLOAT'))
            if 'distribution_signals' in inspector.get_table_names():   # 📉 (586 review M2) the position-ratio lags
                _dsc = [c['name'] for c in inspector.get_columns('distribution_signals')]
                for _dc_ in ('pos_lag_min', 'pos_span_min', 'rsi1h', 'di_diff1h', 'gap15'):
                    if _dc_ not in _dsc:
                        connection.execute(text(f"ALTER TABLE distribution_signals ADD COLUMN {_dc_} FLOAT"))
            if 'nospot_signals' in inspector.get_table_names():   # 🚫🔭 (727 review) columns added after the table's first build
                _nsc = [c['name'] for c in inspector.get_columns('nospot_signals')]
                for _nc_ in ('gla_ts_lag_s', 'oi_vol', 'model_slip_pct', 'shadow_notional_usd'):
                    if _nc_ not in _nsc:
                        connection.execute(text(f"ALTER TABLE nospot_signals ADD COLUMN {_nc_} FLOAT"))
            for _t585 in ('exhaustion_episodes', 'exhaustion_signals'):   # 🌐 (DECISION_LOG 585) the episode universe (NULL = FRENZY)
                if _t585 in inspector.get_table_names() and 'universe' not in [c['name'] for c in inspector.get_columns(_t585)]:
                    connection.execute(text(f"ALTER TABLE {_t585} ADD COLUMN universe VARCHAR(8)"))
            for _t584 in ('exhaustion_signals', 'flatbase_episodes'):   # 📖📊 (DECISION_LOG 584) the depth guard's capacity read on both journals
                if _t584 in inspector.get_table_names():
                    _c584s = [c['name'] for c in inspector.get_columns(_t584)]
                    for _c584, _ty584 in _cap584:
                        if _c584 not in _c584s:
                            connection.execute(text(f"ALTER TABLE {_t584} ADD COLUMN {_c584} {_ty584}"))
            if 'flatbase_episodes' in inspector.get_table_names():   # 🩳⏱ (DECISION_LOG 401) the ledger's hours since the peak
                _fbe_cols = [c['name'] for c in inspector.get_columns('flatbase_episodes')]
                if 'peak_age_h' not in _fbe_cols:
                    connection.execute(text("ALTER TABLE flatbase_episodes ADD COLUMN peak_age_h FLOAT"))
                if 'base_vol_pct' not in _fbe_cols:   # 🤫 (DECISION_LOG 654) the base's daily volatility (observe stamp)
                    connection.execute(text("ALTER TABLE flatbase_episodes ADD COLUMN base_vol_pct FLOAT"))
            # 🌊 Oct-4: surge_triggers.gvol (market volume on the trigger bar)
            if 'surge_triggers' in inspector.get_table_names():
                _sgt_cols = [c['name'] for c in inspector.get_columns('surge_triggers')]
                if 'gvol' not in _sgt_cols:
                    connection.execute(text("ALTER TABLE surge_triggers ADD COLUMN gvol FLOAT"))
                # 📐 Oct-13 (DECISION_LOG 287): surge_triggers.refused_ema_gap (SURGE_LONG_EMA_GAP refusals per window)
                if 'refused_ema_gap' not in _sgt_cols:
                    connection.execute(text("ALTER TABLE surge_triggers ADD COLUMN refused_ema_gap INTEGER DEFAULT 0"))
            # Sep 19 gate 60: bear_monitor_periods.blocked_breadth (bear-breadth floor refusals)
            if 'bear_monitor_periods' in inspector.get_table_names():
                _bmp_cols = [c['name'] for c in inspector.get_columns('bear_monitor_periods')]
                if 'blocked_breadth' not in _bmp_cols:
                    connection.execute(text("ALTER TABLE bear_monitor_periods ADD COLUMN blocked_breadth INTEGER DEFAULT 0"))
            # Aug-22: investors.eth_wallet (optional payout address)
            if 'investors' in inspector.get_table_names():
                _inv_cols = [c['name'] for c in inspector.get_columns('investors')]
                if 'eth_wallet' not in _inv_cols:
                    connection.execute(text("ALTER TABLE investors ADD COLUMN eth_wallet VARCHAR(42)"))
            if 'transactions' in inspector.get_table_names():
                tx_columns = [c['name'] for c in inspector.get_columns('transactions')]
                if 'order_type' not in tx_columns:
                    connection.execute(text("ALTER TABLE transactions ADD COLUMN order_type VARCHAR(15) DEFAULT 'TAKER'"))

            if 'pair_data' in inspector.get_table_names():
                pd_columns = [c['name'] for c in inspector.get_columns('pair_data')]
                if 'ema5_prev3' not in pd_columns:
                    connection.execute(text("ALTER TABLE pair_data ADD COLUMN ema5_prev3 FLOAT"))
                if 'ema20_prev3' not in pd_columns:
                    connection.execute(text("ALTER TABLE pair_data ADD COLUMN ema20_prev3 FLOAT"))
                if 'rsi_prev1' not in pd_columns:
                    connection.execute(text("ALTER TABLE pair_data ADD COLUMN rsi_prev1 FLOAT"))
                if 'rsi_prev2' not in pd_columns:
                    connection.execute(text("ALTER TABLE pair_data ADD COLUMN rsi_prev2 FLOAT"))
                if 'macro_regime' not in pd_columns:
                    connection.execute(text("ALTER TABLE pair_data ADD COLUMN macro_regime VARCHAR(10)"))
                if 'volume_ratio' not in pd_columns:
                    connection.execute(text("ALTER TABLE pair_data ADD COLUMN volume_ratio FLOAT"))
                if 'atr_pct' not in pd_columns:   # ⚡ Sep-30: Top Pairs ATR 5m column (the SURGE ATR floor)
                    connection.execute(text("ALTER TABLE pair_data ADD COLUMN atr_pct FLOAT"))
                if 'ema50' not in pd_columns:
                    connection.execute(text("ALTER TABLE pair_data ADD COLUMN ema50 FLOAT"))

            if 'bot_state' in inspector.get_table_names():
                bs_columns = [c['name'] for c in inspector.get_columns('bot_state')]
                if 'ban_until' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN ban_until FLOAT DEFAULT 0.0"))
                if 'paper_bnb_balance_usd' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN paper_bnb_balance_usd FLOAT DEFAULT 500.0"))
                if 'runtime_initial_total_usd' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN runtime_initial_total_usd FLOAT"))
                if 'live_initial_total_usd' not in bs_columns:       # 🏦 Oct-1: fixed live starting balance (dashboard card)
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN live_initial_total_usd FLOAT"))
                if 'live_baseline_at' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN live_baseline_at DATETIME"))
                if 'live_net_flows_usd' not in bs_columns:           # 🏦 Oct-1: settled deposits / withdrawals kept locally
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN live_net_flows_usd FLOAT"))
                if 'live_flows_cursor_ms' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN live_flows_cursor_ms INTEGER"))
                if 'current_btc_regime' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN current_btc_regime VARCHAR(20)"))
                if 'btc_regime_started_at' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN btc_regime_started_at DATETIME"))
                if 'filter_block_counts_json' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN filter_block_counts_json TEXT"))
                if 'filter_funnel_v2_json' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN filter_funnel_v2_json TEXT"))
                if 'last_bnb_check_at' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN last_bnb_check_at DATETIME"))
                if 'frenzy_last_judged_bar_ms' not in bs_columns:   # ⏪ Oct-6 FRENZY catch-up: last 5m bar a completed pass judged
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN frenzy_last_judged_bar_ms BIGINT"))
                if 'frenzy_unjudged_json' not in bs_columns:      # ⏪ Oct-6: per-pair horizon of pairs a completed pass could not read
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN frenzy_unjudged_json TEXT"))
                if 'app_trades_cursor_ms' not in bs_columns:      # 🧾 (DECISION_LOG 329) Binance-app trade recorder cursor + state
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN app_trades_cursor_ms BIGINT"))
                if 'app_trades_state_json' not in bs_columns:
                    connection.execute(text("ALTER TABLE bot_state ADD COLUMN app_trades_state_json TEXT"))

            # Jun 14 — Phantom Flip cohort sub-division (matched-long fade by C/W family)
            if 'phantom_flips' in inspector.get_table_names():
                pf_columns = [c['name'] for c in inspector.get_columns('phantom_flips')]
                if 'entry_cohort' not in pf_columns:
                    connection.execute(text("ALTER TABLE phantom_flips ADD COLUMN entry_cohort VARCHAR(8)"))
                # Jun 15 — full entry-indicator capture on phantoms (RSI/ATR/fan-ratio/regime
                # parity with the flip Order) so the phantom POOL is analyzable cross-batch.
                _pf_float = [
                    'entry_gap',
                    'entry_rsi', 'entry_rsi_prev', 'entry_adx', 'entry_adx_prev', 'entry_adx_delta',
                    'entry_pos_di', 'entry_neg_di', 'entry_ema_gap_5_8', 'entry_ema_gap_8_13',
                    'entry_ema5_stretch', 'entry_price_vs_ema5_pct', 'entry_atr_pct',
                    'entry_pair_ema20_ema50_gap_pct', 'entry_dist_from_ema13_pct', 'entry_range_position',
                    'entry_btc_adx', 'entry_btc_rsi', 'entry_btc_ema20_slope', 'entry_btc_1h_slope',
                    'entry_btc_dist_from_ema13_pct',
                    'entry_btc_trend_gap_pct',  # Jul 8 — flip depth gate (flip_short_btc_trend_gap_min) surface
                    # full-parity round 2 (Jun 15)
                    'entry_ema20_slope', 'entry_ema50_slope', 'entry_global_volume_ratio',
                    'entry_pair_volume_ratio', 'entry_bull_pct', 'entry_bear_pct', 'entry_pair_volume_24h_usd',
                    'entry_quality_score',  # Float to match Order.entry_quality_score
                    # full-parity round 3 (Jun 15) — BTC prev/higher-TF companions so flips feed
                    # the "by BTC ... Direction / Volatility / 1h RSI" tables (they compare cur vs prev)
                    'entry_btc_adx_prev', 'entry_btc_rsi_prev', 'entry_btc_rsi_prev6',
                    'entry_btc_atr_pct', 'entry_btc_rsi_1h', 'entry_btc_rsi_1h_prev',
                ]
                for _col in _pf_float:
                    if _col not in pf_columns:
                        connection.execute(text(f"ALTER TABLE phantom_flips ADD COLUMN {_col} FLOAT"))
                for _col in ('entry_pair_rank',):
                    if _col not in pf_columns:
                        connection.execute(text(f"ALTER TABLE phantom_flips ADD COLUMN {_col} INTEGER"))
                for _col in ('entry_macro_trend', 'entry_btc_regime'):
                    if _col not in pf_columns:
                        connection.execute(text(f"ALTER TABLE phantom_flips ADD COLUMN {_col} VARCHAR(20)"))

            if 'investors' not in inspector.get_table_names():
                connection.execute(text("""
                    CREATE TABLE investors (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name VARCHAR(100) NOT NULL UNIQUE,
                        shares FLOAT NOT NULL DEFAULT 0.0,
                        total_deposited FLOAT NOT NULL DEFAULT 0.0,
                        total_withdrawn FLOAT NOT NULL DEFAULT 0.0,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                """))
            # Jun 1, 2026 — dated cash-flow ledger per investor
            if 'investor_ledger' not in inspector.get_table_names():
                connection.execute(text("""
                    CREATE TABLE investor_ledger (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        investor_id INTEGER NOT NULL,
                        type VARCHAR(12) NOT NULL,
                        amount FLOAT NOT NULL,
                        nav_at_time FLOAT,
                        shares_delta FLOAT,
                        note VARCHAR(200),
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                """))
                connection.execute(text(
                    "CREATE INDEX IF NOT EXISTS ix_investor_ledger_investor_id ON investor_ledger (investor_id)"
                ))
            # Jul 3, 2026 — investors table: enforce AUTOINCREMENT (never reuse a deleted
            # investor's id — recycled ids inherited the old id's ledger history). Rebuild
            # once (SQLite can't ALTER-in AUTOINCREMENT), then seed sqlite_sequence past
            # every id ever seen in investor_ledger so no historical ledger row can ever
            # re-attach to a future investor.
            if 'investors' in inspector.get_table_names():
                _inv_sql = connection.execute(text(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='investors'"
                )).scalar() or ''
                if 'AUTOINCREMENT' not in _inv_sql.upper():
                    connection.execute(text("""
                        CREATE TABLE investors_new (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            name VARCHAR(100) NOT NULL UNIQUE,
                            shares FLOAT NOT NULL DEFAULT 0.0,
                            total_deposited FLOAT NOT NULL DEFAULT 0.0,
                            total_withdrawn FLOAT NOT NULL DEFAULT 0.0,
                            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                            eth_wallet VARCHAR(42)
                        )
                    """))
                    # eth_wallet is guaranteed present here: its ALTER guard runs earlier in this function (Aug-22)
                    connection.execute(text(
                        "INSERT INTO investors_new (id, name, shares, total_deposited, total_withdrawn, created_at, eth_wallet) "
                        "SELECT id, name, shares, total_deposited, total_withdrawn, created_at, eth_wallet FROM investors"
                    ))
                    connection.execute(text("DROP TABLE investors"))
                    connection.execute(text("ALTER TABLE investors_new RENAME TO investors"))
                    _max_seen = connection.execute(text(
                        "SELECT MAX(m) FROM (SELECT COALESCE(MAX(id),0) AS m FROM investors "
                        "UNION ALL SELECT COALESCE(MAX(investor_id),0) FROM investor_ledger)"
                    )).scalar() or 0
                    connection.execute(text("DELETE FROM sqlite_sequence WHERE name='investors'"))
                    connection.execute(text(
                        "INSERT INTO sqlite_sequence (name, seq) VALUES ('investors', :s)"
                    ), {"s": int(_max_seen)})
            # Jul 2, 2026 — daily NAV/share snapshots (deposit-proof performance record)
            if 'nav_snapshots' not in inspector.get_table_names():
                connection.execute(text("""
                    CREATE TABLE nav_snapshots (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        date VARCHAR(10) NOT NULL UNIQUE,
                        portfolio_value FLOAT NOT NULL,
                        total_shares FLOAT NOT NULL,
                        nav_per_share FLOAT NOT NULL,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                """))
                connection.execute(text(
                    "CREATE INDEX IF NOT EXISTS ix_nav_snapshots_date ON nav_snapshots (date)"
                ))

        await conn.run_sync(_migrate)

    # ────────────────────────────────────────────────────────────────────
    # One-off data migration (May 17, 2026): rename BREAKEVEN_SL_L* close_reason
    # values to BREAKEVEN_EXIT_L* (the close is a BE floor exit, not a stop loss).
    # Idempotent: matches only the legacy prefix.
    # ────────────────────────────────────────────────────────────────────
    async with engine.begin() as conn:
        def _rename_breakeven(connection):
            inspector = sa_inspect(connection)
            if 'orders' in inspector.get_table_names():
                result = connection.execute(text(
                    "UPDATE orders SET close_reason = 'BREAKEVEN_EXIT' || substr(close_reason, 13) "
                    "WHERE close_reason LIKE 'BREAKEVEN_SL%'"
                ))
                if result.rowcount > 0:
                    print(f"[DB_MIGRATE] Renamed {result.rowcount} BREAKEVEN_SL_L* rows -> BREAKEVEN_EXIT_L*")
        await conn.run_sync(_rename_breakeven)

    # ────────────────────────────────────────────────────────────────────
    # One-off data migration: backfill legacy CHOPPY rows with the new
    # CHOPPY_WEAK / CHOPPY_FLAT sub-labels.  Idempotent: skips if any row
    # already has a sub-label (meaning we've already backfilled once).
    #
    # For entry_btc_regime we have the stored entry_btc_adx and
    # entry_btc_ema20_slope, so reclassification is ground-truth.
    #
    # For exit_btc_regime we do NOT store exit ADX/slope historically —
    # so we use the entry values as a proxy.  This is reasonable because
    # the bot's trades are short (typically <1h) and BTC rarely flips
    # sub-regime within that window.  Slightly inaccurate for long-held
    # trades, but keeps within-trade consistency so the Regime Transition
    # Impact analysis doesn't treat every legacy CHOPPY trade as a shift.
    # ────────────────────────────────────────────────────────────────────
    async with engine.begin() as conn:
        from sqlalchemy import text

        def _backfill_choppy_split(connection):
            import logging
            _log = logging.getLogger("database")

            # Idempotency guard
            already = connection.execute(text(
                "SELECT COUNT(*) FROM orders "
                "WHERE entry_btc_regime IN ('CHOPPY_WEAK', 'CHOPPY_FLAT') "
                "   OR exit_btc_regime IN ('CHOPPY_WEAK', 'CHOPPY_FLAT')"
            )).scalar()
            if already and already > 0:
                _log.info(f"[MIGRATION] CHOPPY split backfill: already migrated ({already} sub-label rows present), skipping")
                return

            rows = connection.execute(text(
                "SELECT id, entry_btc_adx, entry_btc_ema20_slope, "
                "       entry_btc_regime, exit_btc_regime "
                "FROM orders "
                "WHERE (entry_btc_regime = 'CHOPPY' OR exit_btc_regime = 'CHOPPY') "
                "  AND entry_btc_adx IS NOT NULL "
                "  AND entry_btc_ema20_slope IS NOT NULL"
            )).fetchall()

            if not rows:
                _log.info("[MIGRATION] CHOPPY split backfill: no legacy CHOPPY rows to update")
                return

            updated = 0
            skipped = 0
            for row in rows:
                adx = row.entry_btc_adx
                slope = row.entry_btc_ema20_slope

                # Mirror classify_btc_regime's CHOPPY logic
                if adx < 18:
                    new_label = "CHOPPY_WEAK"
                elif abs(slope) < 0.02:
                    new_label = "CHOPPY_FLAT"
                else:
                    # Row is tagged CHOPPY but the values don't fit either
                    # sub-bucket — shouldn't happen given the old classifier,
                    # but skip defensively.
                    skipped += 1
                    continue

                new_entry = new_label if row.entry_btc_regime == "CHOPPY" else row.entry_btc_regime
                new_exit = new_label if row.exit_btc_regime == "CHOPPY" else row.exit_btc_regime

                connection.execute(
                    text("UPDATE orders SET entry_btc_regime = :entry, exit_btc_regime = :exit WHERE id = :oid"),
                    {"entry": new_entry, "exit": new_exit, "oid": row.id}
                )
                updated += 1

            _log.info(
                f"[MIGRATION] CHOPPY split backfill: updated {updated} orders "
                f"(skipped {skipped} defensively; exit_btc_regime uses entry ADX/slope as proxy)"
            )

        await conn.run_sync(_backfill_choppy_split)

        # Aug-25/26: the FIVE one-shot row repairs (DOGE id5 stale-fill + slippage field,
        # PROM id7 ghost leg, HYPE id16 partial-size + desired-notional restore) LIVED HERE —
        # executed + verified on the pre-reset DB, then REMOVED before the B5 reset so no
        # id-keyed SQL faces a fresh database (review-queued removal; full text in git
        # history at 11f9a34 / 93eb696 / d231539 / fdcdefc).


async def get_db():
    """Dependency for getting database session"""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await locked_commit(session)  # per-request implicit commit joins the fair write queue
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
