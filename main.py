"""
main.py — UPI Fraud Detection: Main Entry Point
=================================================
Orchestrates the execution of all project phases.
Run with: python main.py --phase <number>

Usage:
    python main.py --phase 1    # Dataset Inspection
    python main.py --phase 2    # Data Preprocessing
    python main.py --phase 3    # Exploratory Data Analysis
    python main.py --phase 4    # Anomaly Detection & User Profiling
    python main.py --phase 5    # Machine Learning Model Training
    python main.py --phase 6    # Threshold Optimization
    python main.py --phase 7    # Model Evaluation
    python main.py --phase 8    # Explainable AI (SHAP)
    python main.py --phase 9    # Final Fraud Detection System
    python main.py --phase all  # Run all phases sequentially
"""

import argparse
import sys
import os
import time

# Fix Windows console encoding for Unicode output
if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(
        description="UPI Fraud Detection — Machine Learning Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --phase 1      Run Phase 1: Dataset Inspection
  python main.py --phase all    Run all phases sequentially
        """
    )
    parser.add_argument(
        "--phase",
        type=str,
        required=True,
        choices=["1", "2", "3", "4", "5", "6", "7", "8", "9", "all"],
        help="Phase number to execute (1-9) or 'all' for sequential execution."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional: Explicit path to the dataset CSV file."
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("  UPI FRAUD DETECTION — MACHINE LEARNING PROJECT")
    print("=" * 70)
    print(f"  Phase requested: {args.phase}")
    print(f"  Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # =========================================================================
    # Phase Execution
    # =========================================================================
    
    if args.phase in ["1", "all"]:
        from src.data_loader import run_phase1
        results = run_phase1()
        
        if args.phase == "1":
            print("\n✓ Phase 1 completed. Review the results above.")
            print("  When ready, run: python main.py --phase 2")
            return
    
    if args.phase in ["2", "all"]:
        from src.preprocessing import run_phase2
        results = run_phase2()
        
        if args.phase == "2":
            print("\n✓ Phase 2 completed. Review the results above.")
            print("  When ready, run: python main.py --phase 3")
            return
    
    if args.phase in ["3", "all"]:
        from src.eda import run_phase3
        results = run_phase3()
        
        if args.phase == "3":
            print("\n✓ Phase 3 completed. Review the results above.")
            print("  When ready, run: python main.py --phase 4")
            return
    
    if args.phase in ["4", "all"]:
        from src.anomaly_detection import run_phase4
        results = run_phase4()
        
        if args.phase == "4":
            print("\n✓ Phase 4 completed. Review the results above.")
            print("  When ready, run: python main.py --phase 5")
            return
    
    if args.phase in ["5", "all"]:
        from src.model_training import run_phase5
        results = run_phase5()
        
        if args.phase == "5":
            print("\n✓ Phase 5 completed. Review the results above.")
            print("  When ready, run: python main.py --phase 6")
            return
    
    if args.phase in ["6", "all"]:
        from src.threshold_optimization import run_phase6
        results = run_phase6()
        
        if args.phase == "6":
            print("\n✓ Phase 6 completed. Review the results above.")
            print("  When ready, run: python main.py --phase 7")
            return
    
    if args.phase in ["7", "all"]:
        from src.model_evaluation import run_phase7
        results = run_phase7()
        
        if args.phase == "7":
            print("\n✓ Phase 7 completed. Review the results above.")
            print("  When ready, run: python main.py --phase 8")
            return
    
    if args.phase in ["8", "all"]:
        from src.explainability import run_phase8
        results = run_phase8()
        
        if args.phase == "8":
            print("\n✓ Phase 8 completed. Review the results above.")
            print("  When ready, run: python main.py --phase 9")
            return
    
    if args.phase in ["9", "all"]:
        print("\n[Phase 9: Final Fraud Detection System — Not yet implemented]")
        if args.phase == "9":
            return
    
    print("\n✓ All requested phases completed.")


if __name__ == "__main__":
    main()
