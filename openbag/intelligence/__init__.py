"""Repository and issue intelligence for OpenBag."""

from openbag.intelligence.architecture_mapper import (
    ArchitectureMapper,
    ArchitectureReport,
    EntryPoint,
    ImportantModule,
    ModuleEdge,
    format_markdown_report,
    generate_directory_tree,
)
from openbag.intelligence.issue_classifier import IssueAnalysis, IssueClassifier
from openbag.intelligence.onboarding import (
    ImportantFile,
    OnboardingGenerator,
    OnboardingGuide,
    ReadingRecommendation,
    RunInstruction,
    TestingInstruction,
    format_onboarding_markdown,
)
from openbag.intelligence.repository_analyzer import (
    ArchitectureSummary,
    FileReference,
    RepositoryAnalyzer,
    RepositoryAnswer,
)
from openbag.intelligence.technology_detector import (
    Dependency,
    Technology,
    TechnologyDetector,
    TechnologySummary,
)

__all__ = [
    "ArchitectureMapper",
    "ArchitectureReport",
    "ArchitectureSummary",
    "Dependency",
    "EntryPoint",
    "FileReference",
    "ImportantFile",
    "ImportantModule",
    "IssueAnalysis",
    "IssueClassifier",
    "ModuleEdge",
    "OnboardingGenerator",
    "OnboardingGuide",
    "ReadingRecommendation",
    "RepositoryAnalyzer",
    "RepositoryAnswer",
    "RunInstruction",
    "Technology",
    "TechnologyDetector",
    "TechnologySummary",
    "TestingInstruction",
    "format_markdown_report",
    "format_onboarding_markdown",
    "generate_directory_tree",
]
