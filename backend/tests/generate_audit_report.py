"""
Audit Report Generator

Runs comprehensive tests and generates AUDIT_REPORT.md

Usage:
    cd backend
    python tests/generate_audit_report.py
"""

import subprocess
import datetime
import sys
from pathlib import Path


def run_tests():
    """Run pytest and capture results"""
    print("Running comprehensive test suite...")
    print("This may take 2-3 minutes...\n")

    result = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            "tests/test_comprehensive_audit.py",
            "-v",
            "--tb=short",
            "--color=yes"
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent
    )

    return result.returncode, result.stdout, result.stderr


def parse_results(stdout, stderr):
    """Parse test results into categories"""
    solid = []
    missing = []
    broken = []
    incomplete = []

    # Parse stdout for status messages
    for line in stdout.split("\n"):
        if "✅ SOLID" in line:
            solid.append(line.strip())
        elif "❌ MISSING" in line:
            missing.append(line.strip())
        elif "❌ BROKEN" in line:
            broken.append(line.strip())
        elif "⚠️ INCOMPLETE" in line:
            incomplete.append(line.strip())

    # Count test results
    passed = stdout.count(" PASSED")
    failed = stdout.count(" FAILED")
    skipped = stdout.count(" SKIPPED")

    return solid, missing, broken, incomplete, passed, failed, skipped


def generate_report(solid, missing, broken, incomplete, passed, failed, skipped):
    """Generate Markdown audit report"""

    total_checks = len(solid) + len(missing) + len(broken) + len(incomplete)
    if total_checks == 0:
        total_checks = 1  # Avoid division by zero

    readiness_score = (len(solid) / total_checks) * 100

    # Determine overall status
    if not broken and not missing:
        overall_status = "✅ PRODUCTION READY"
    elif not broken:
        overall_status = "⚠️ READY FOR STAGING"
    else:
        overall_status = "❌ NOT READY"

    report = f"""# FinCommerce Engine - System Audit Report

**Generated:** {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Auditor:** Automated Test Suite v1.0
**Project:** PriceSense / FinCommerce Engine

═══════════════════════════════════════════════════════════
## 📊 EXECUTIVE SUMMARY
═══════════════════════════════════════════════════════════

**Overall Status:** {overall_status}

| Category | Count |
|----------|-------|
| ✅ SOLID (Production-Ready) | {len(solid)} |
| ❌ MISSING (Not Implemented) | {len(missing)} |
| ❌ BROKEN (Implemented but Failing) | {len(broken)} |
| ⚠️ INCOMPLETE (Partially Working) | {len(incomplete)} |

**Test Results:**
- Passed: {passed}
- Failed: {failed}
- Skipped: {skipped}

**Readiness Score:** {readiness_score:.1f}%

"""

    # Add readiness bar
    bar_length = 50
    filled = int(readiness_score / 100 * bar_length)
    bar = "█" * filled + "░" * (bar_length - filled)
    report += f"```\n{bar} {readiness_score:.1f}%\n```\n\n"

    report += f"""═══════════════════════════════════════════════════════════
## ✅ SOLID COMPONENTS (Production-Ready)
═══════════════════════════════════════════════════════════

These components are fully functional and ready for production:

"""

    if solid:
        for item in solid:
            report += f"- {item}\n"
    else:
        report += "*No components verified as solid yet.*\n"

    report += f"""
═══════════════════════════════════════════════════════════
## ❌ MISSING COMPONENTS (Not Implemented)
═══════════════════════════════════════════════════════════

These components are not yet implemented:

"""

    if missing:
        for item in missing:
            report += f"- {item}\n"
    else:
        report += "✅ **No missing components!**\n"

    report += f"""
═══════════════════════════════════════════════════════════
## ❌ BROKEN COMPONENTS (Implemented but Failing)
═══════════════════════════════════════════════════════════

These components exist but are not working correctly:

"""

    if broken:
        for item in broken:
            report += f"- {item}\n"
    else:
        report += "✅ **No broken components!**\n"

    report += f"""
═══════════════════════════════════════════════════════════
## ⚠️ INCOMPLETE COMPONENTS (Partially Working)
═══════════════════════════════════════════════════════════

These components work but need improvements or have fallback behavior:

"""

    if incomplete:
        for item in incomplete:
            report += f"- {item}\n"
    else:
        report += "✅ **All components are complete!**\n"

    report += f"""
═══════════════════════════════════════════════════════════
## 🎯 REMEDIATION PLAN
═══════════════════════════════════════════════════════════

### Priority 1: Fix BROKEN Components (Critical)

"""

    if broken:
        for i, item in enumerate(broken[:10], 1):
            cleaned = item.replace("❌ BROKEN:", "").strip()
            report += f"{i}. {cleaned}\n"

        if len(broken) > 10:
            report += f"\n*...and {len(broken) - 10} more broken components*\n"
    else:
        report += "✅ **No critical issues!**\n"

    report += f"""
### Priority 2: Implement MISSING Components (High)

"""

    if missing:
        for i, item in enumerate(missing[:10], 1):
            cleaned = item.replace("❌ MISSING:", "").strip()
            report += f"{i}. {cleaned}\n"

        if len(missing) > 10:
            report += f"\n*...and {len(missing) - 10} more missing components*\n"
    else:
        report += "✅ **All components implemented!**\n"

    report += f"""
### Priority 3: Complete INCOMPLETE Components (Medium)

"""

    if incomplete:
        for i, item in enumerate(incomplete[:10], 1):
            cleaned = item.replace("⚠️ INCOMPLETE:", "").strip()
            report += f"{i}. {cleaned}\n"

        if len(incomplete) > 10:
            report += f"\n*...and {len(incomplete) - 10} more incomplete components*\n"
    else:
        report += "✅ **All components complete!**\n"

    report += """

═══════════════════════════════════════════════════════════
## 📋 NEXT STEPS
═══════════════════════════════════════════════════════════

1. **Fix all BROKEN components** (these will block production)
2. **Review MISSING components** (determine if needed for MVP)
3. **Improve INCOMPLETE components** (nice-to-have improvements)
4. **Run manual verification checklist** (see `MANUAL_VERIFICATION_CHECKLIST.md`)
5. **Deploy to staging** for beta testing (if ready)

═══════════════════════════════════════════════════════════
## 🚀 DEPLOYMENT RECOMMENDATION
═══════════════════════════════════════════════════════════

"""

    if not broken:
        if not missing:
            report += """✅ **READY FOR PRODUCTION**

All components are solid. Core functionality is complete.

**Recommendation:** Proceed with production deployment after completing manual verification checklist.

**Estimated Readiness:** 95-100%
"""
        else:
            report += """⚠️ **READY FOR STAGING**

Some components missing but core functionality works. System can handle basic operations.

**Recommendation:** Deploy to staging for beta testing. Complete missing components based on user feedback.

**Estimated Readiness:** 70-85%
"""
    else:
        report += """❌ **NOT READY**

Critical components are broken and must be fixed before deployment.

**Recommendation:** Address all BROKEN components before proceeding. System will not function reliably.

**Estimated Readiness:** <70%
"""

    report += """
═══════════════════════════════════════════════════════════
## 📝 DETAILED TEST RESULTS
═══════════════════════════════════════════════════════════

For detailed test output, see the console output above or run:
```bash
cd backend
pytest tests/test_comprehensive_audit.py -v
```

═══════════════════════════════════════════════════════════
## 🔍 MANUAL CHECKS REQUIRED
═══════════════════════════════════════════════════════════

Some verifications require human judgment. Complete the manual checklist:

**File:** `MANUAL_VERIFICATION_CHECKLIST.md`

Key manual checks:
- [ ] API documentation accuracy (Swagger UI)
- [ ] End-to-end user flow testing
- [ ] Security configuration review
- [ ] Performance under load (100+ concurrent users)
- [ ] Data quality verification
- [ ] Deployment readiness

═══════════════════════════════════════════════════════════

**Report Generated:** {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Audit Version:** 1.0
**Next Audit:** Schedule after remediation (1 week recommended)
"""

    return report


def main():
    print("=" * 80)
    print(" " * 20 + "COMPREHENSIVE SYSTEM AUDIT")
    print("       PriceSense / FinCommerce Engine - LangGraph Edition")
    print("=" * 80)
    print()

    # Check if backend server is running
    print("🔍 Pre-flight check: Verifying backend server...")
    try:
        import requests
        response = requests.get("http://localhost:8000/api/health", timeout=3)
        if response.status_code == 200:
            print("✅ Backend server is running\n")
        else:
            print(f"⚠️  Backend returned status {response.status_code}\n")
    except Exception as e:
        print(f"❌ Backend server not reachable: {e}")
        print("   Please start the backend first:")
        print("   cd backend && python -m uvicorn main:app --host 0.0.0.0 --port 8000\n")
        sys.exit(1)

    # Run tests
    returncode, stdout, stderr = run_tests()

    # Parse results
    solid, missing, broken, incomplete, passed, failed, skipped = parse_results(stdout, stderr)

    # Generate report
    report = generate_report(solid, missing, broken, incomplete, passed, failed, skipped)

    # Save report to project root
    report_path = Path(__file__).parent.parent.parent / "AUDIT_REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    # Print summary
    print("\n" + "=" * 80)
    print(" " * 30 + "AUDIT COMPLETE")
    print("=" * 80)
    print(f"✅ SOLID:      {len(solid):3d} components")
    print(f"❌ MISSING:    {len(missing):3d} components")
    print(f"❌ BROKEN:     {len(broken):3d} components")
    print(f"⚠️  INCOMPLETE: {len(incomplete):3d} components")
    print("=" * 80)
    print(f"\n📄 Report saved to: {report_path}")
    print("\n📋 Next: Review MANUAL_VERIFICATION_CHECKLIST.md")
    print("\n" + "=" * 80)

    # Exit with test result code
    sys.exit(returncode)


if __name__ == "__main__":
    main()
