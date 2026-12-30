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
from openbag.intelligence.issue_guidance import (
    ImplementationStep,
    IssueExplanation,
    IssueGuidance,
    IssueGuidanceGenerator,
    RelevantFile,
    RelevantSymbol,
    RequiredSkill,
    TestSuggestion,
    format_issue_guidance_markdown,
)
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
    "ImplementationStep",
    "ImportantFile",
    "ImportantModule",
    "IssueAnalysis",
    "IssueClassifier",
    "IssueExplanation",
    "IssueGuidance",
    "IssueGuidanceGenerator",
    "ModuleEdge",
    "OnboardingGenerator",
    "OnboardingGuide",
    "ReadingRecommendation",
    "RelevantFile",
    "RelevantSymbol",
    "RepositoryAnalyzer",
    "RepositoryAnswer",
    "RequiredSkill",
    "RunInstruction",
    "Technology",
    "TechnologyDetector",
    "TechnologySummary",
    "TestSuggestion",
    "TestingInstruction",
    "format_issue_guidance_markdown",
    "format_markdown_report",
    "format_onboarding_markdown",
    "generate_directory_tree",
]
