"""Evidence report generation for V&V review."""

from __future__ import annotations

import json
import textwrap
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from robotics_vv.analysis.metrics import MetricsReport
from robotics_vv.runner.coverage import CoverageReport
from robotics_vv.runner.harness import SuiteResult


class ReportGenerator:
    """Generates formatted V&V evidence reports.

    Produces both human-readable text reports and machine-readable JSON
    reports suitable for formal V&V review documentation.
    """

    REPORT_VERSION = "1.0.0"

    # ------------------------------------------------------------------
    # Text report
    # ------------------------------------------------------------------

    def generate_text_report(
        self,
        suite_result: SuiteResult,
        coverage: Optional[CoverageReport] = None,
        metrics: Optional[List[MetricsReport]] = None,
    ) -> str:
        """Generate a professional formatted text evidence report.

        Args:
            suite_result: Aggregated test suite results.
            coverage: Optional coverage report.
            metrics: Optional list of per-scenario metrics reports.

        Returns:
            A multi-section formatted string.
        """
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        sections: List[str] = []

        # Title
        sections.append(self._section_bar("="))
        sections.append("  ROBOTICS V&V EVIDENCE REPORT")
        sections.append(f"  Generated: {now}")
        sections.append(f"  Report version: {self.REPORT_VERSION}")
        sections.append(self._section_bar("="))
        sections.append("")

        # Executive summary
        sections.append(self._heading("EXECUTIVE SUMMARY"))
        sections.append(f"  Total scenarios executed : {len(suite_result.results)}")
        sections.append(f"  Passed                  : {suite_result.total_passed}")
        sections.append(f"  Failed                  : {suite_result.total_failed}")
        sections.append(f"  Pass rate               : {suite_result.pass_rate * 100:.1f}%")
        if suite_result.summary_stats:
            sections.append(f"  Mean wall-clock time    : {suite_result.summary_stats.get('mean_duration', 0):.3f}s")
            sections.append(f"  Mean max position error : {suite_result.summary_stats.get('mean_max_position_error', 0):.4f}m")
        verdict = "PASS" if suite_result.total_failed == 0 else "FAIL"
        sections.append(f"\n  Overall verdict: ** {verdict} **")
        sections.append("")

        # Test matrix
        sections.append(self._heading("TEST MATRIX"))
        sections.append(f"  {'Scenario':<45} {'Result':<8} {'Duration':>10} {'Errors':>8}")
        sections.append("  " + "-" * 75)
        for r in suite_result.results:
            status = "PASS" if r.passed else "FAIL"
            max_err = ""
            if r.sim_result and r.sim_result.position_errors:
                max_err = f"{max(r.sim_result.position_errors):.3f}"
            sections.append(
                f"  {r.scenario_name:<45} {status:<8} {r.duration:>9.3f}s {max_err:>8}"
            )
        sections.append("")

        # Pass/fail detail for failures
        failures = [r for r in suite_result.results if not r.passed]
        if failures:
            sections.append(self._heading("FAILURE DETAILS"))
            for r in failures:
                sections.append(f"  Scenario: {r.scenario_name}")
                sections.append(f"    Termination : {r.sim_result.termination_reason if r.sim_result else 'N/A'}")
                sections.append(f"    Collisions  : {r.sim_result.collisions if r.sim_result else 'N/A'}")
                sections.append(f"    Safety viol.: {r.sim_result.safety_violations if r.sim_result else 'N/A'}")
                sections.append(f"    Waypoints   : {r.sim_result.waypoints_reached if r.sim_result else 'N/A'}")
                sections.append("    Criteria evaluation:")
                for criterion, met in r.criteria_evaluation.items():
                    mark = "OK" if met else "FAIL"
                    sections.append(f"      [{mark:>4}] {criterion}")
                sections.append("")

        # Coverage
        if coverage is not None:
            sections.append(self._heading("COVERAGE SUMMARY"))
            sections.append(f"  Tag coverage       : {coverage.tag_coverage_pct * 100:.1f}%")
            sections.append(f"  Fault coverage     : {coverage.fault_coverage_pct * 100:.1f}%")
            sections.append(f"  Requirement coverage: {coverage.requirement_coverage_pct * 100:.1f}%")
            sections.append(f"  Unique scenarios   : {coverage.unique_scenarios_run}")
            sections.append(f"  Total runs         : {coverage.total_scenarios_run}")
            if coverage.gaps:
                sections.append("\n  Coverage gaps:")
                for gap in coverage.gaps:
                    sections.append(f"    - {gap}")
            sections.append("")

        # Metrics summary
        if metrics:
            sections.append(self._heading("METRICS SUMMARY"))
            sections.append(f"  {'Scenario':<35} {'RMSE':>8} {'Max Err':>8} {'Path Eff':>9} {'Collisions':>11}")
            sections.append("  " + "-" * 75)
            for m in metrics:
                sections.append(
                    f"  {m.scenario_name:<35} "
                    f"{m.position.rmse:>7.4f}m "
                    f"{m.position.max_error:>7.4f}m "
                    f"{m.performance.path_efficiency:>8.2%} "
                    f"{m.safety.total_collisions:>11}"
                )
            sections.append("")

        # Fault injection summary
        sections.append(self._heading("FAULT INJECTION RESULTS"))
        fault_scenarios = [
            r for r in suite_result.results
            if r.sim_result and r.sim_result.fault_log
        ]
        if fault_scenarios:
            for r in fault_scenarios:
                sections.append(f"  Scenario: {r.scenario_name} ({'PASS' if r.passed else 'FAIL'})")
                for fe in r.sim_result.fault_log:  # type: ignore[union-attr]
                    sections.append(
                        f"    t={fe.get('time', 0):.1f}s  "
                        f"{fe.get('type', '?')}:{fe.get('target', '?')} "
                        f"sev={fe.get('severity', '?')}"
                    )
                sections.append("")
        else:
            sections.append("  No fault injection scenarios in this suite.")
            sections.append("")

        # Recommendations
        sections.append(self._heading("RECOMMENDATIONS"))
        if suite_result.total_failed == 0:
            sections.append("  All scenarios passed. Consider expanding the test suite")
            sections.append("  with higher-difficulty generated scenarios.")
        else:
            sections.append("  The following areas require attention:")
            for r in failures:
                reason = r.sim_result.termination_reason if r.sim_result else "unknown"
                sections.append(f"    - {r.scenario_name}: {reason}")
            sections.append("")
            sections.append("  Run automated triage (FailureTriage.analyze) for detailed root cause analysis.")
        sections.append("")

        sections.append(self._section_bar("="))
        sections.append("  END OF REPORT")
        sections.append(self._section_bar("="))

        return "\n".join(sections)

    # ------------------------------------------------------------------
    # JSON report
    # ------------------------------------------------------------------

    def generate_json_report(
        self,
        suite_result: SuiteResult,
        coverage: Optional[CoverageReport] = None,
        metrics: Optional[List[MetricsReport]] = None,
    ) -> str:
        """Generate a machine-readable JSON evidence report.

        Args:
            suite_result: Aggregated test suite results.
            coverage: Optional coverage report.
            metrics: Optional list of per-scenario metrics reports.

        Returns:
            A JSON string.
        """
        now = datetime.now(timezone.utc).isoformat()

        report_dict: Dict[str, Any] = {
            "report_version": self.REPORT_VERSION,
            "generated_at": now,
            "summary": {
                "total_scenarios": len(suite_result.results),
                "total_passed": suite_result.total_passed,
                "total_failed": suite_result.total_failed,
                "pass_rate": suite_result.pass_rate,
                "summary_stats": suite_result.summary_stats,
            },
            "results": [],
        }

        for r in suite_result.results:
            entry: Dict[str, Any] = {
                "scenario_name": r.scenario_name,
                "passed": r.passed,
                "duration": r.duration,
                "timestamp": r.timestamp,
                "criteria_evaluation": r.criteria_evaluation,
            }
            if r.sim_result:
                entry["sim_result"] = {
                    "sim_time": r.sim_result.sim_time,
                    "waypoints_reached": r.sim_result.waypoints_reached,
                    "collisions": r.sim_result.collisions,
                    "safety_violations": r.sim_result.safety_violations,
                    "termination_reason": r.sim_result.termination_reason,
                    "max_position_error": max(r.sim_result.position_errors) if r.sim_result.position_errors else 0.0,
                    "fault_log": r.sim_result.fault_log,
                }
            report_dict["results"].append(entry)

        if coverage is not None:
            report_dict["coverage"] = {
                "total_scenarios_run": coverage.total_scenarios_run,
                "unique_scenarios_run": coverage.unique_scenarios_run,
                "overall_pass_rate": coverage.overall_pass_rate,
                "tag_coverage_pct": coverage.tag_coverage_pct,
                "fault_coverage_pct": coverage.fault_coverage_pct,
                "requirement_coverage_pct": coverage.requirement_coverage_pct,
                "gaps": coverage.gaps,
                "scenario_coverage": {
                    k: {
                        "tag": v.tag,
                        "run_count": v.run_count,
                        "pass_count": v.pass_count,
                        "fail_count": v.fail_count,
                        "pass_rate": v.pass_rate,
                    }
                    for k, v in coverage.scenario_coverage.items()
                },
                "fault_coverage": {
                    k: {
                        "fault_type": v.fault_type,
                        "run_count": v.run_count,
                        "pass_count": v.pass_count,
                        "fail_count": v.fail_count,
                        "pass_rate": v.pass_rate,
                    }
                    for k, v in coverage.fault_coverage.items()
                },
            }

        if metrics is not None:
            report_dict["metrics"] = []
            for m in metrics:
                report_dict["metrics"].append({
                    "scenario_name": m.scenario_name,
                    "position": {
                        "rmse": m.position.rmse,
                        "max_error": m.position.max_error,
                        "percentile_95": m.position.percentile_95,
                        "mean_error": m.position.mean_error,
                    },
                    "safety": {
                        "total_collisions": m.safety.total_collisions,
                        "total_safety_violations": m.safety.total_safety_violations,
                        "min_obstacle_clearance": m.safety.min_obstacle_clearance,
                        "time_to_first_collision": m.safety.time_to_first_collision,
                    },
                    "performance": {
                        "completion_time": m.performance.completion_time,
                        "path_length": m.performance.path_length,
                        "optimal_path_length": m.performance.optimal_path_length,
                        "path_efficiency": m.performance.path_efficiency,
                        "waypoints_reached": m.performance.waypoints_reached,
                        "replanning_count": m.performance.replanning_count,
                    },
                    "localization": {
                        "nees": m.localization.nees,
                        "innovation_consistency": m.localization.innovation_consistency,
                        "covariance_trace_mean": m.localization.covariance_trace_mean,
                        "covariance_trace_max": m.localization.covariance_trace_max,
                    },
                })

        return json.dumps(report_dict, indent=2, default=str)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _heading(title: str) -> str:
        return f"\n  --- {title} {'---' * 10}\n"

    @staticmethod
    def _section_bar(char: str = "=") -> str:
        return "  " + char * 76
