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
from openbag.intelligence.contribution_workflow import (
    ContributionOpportunity,
    ContributionWorkflow,
    ContributionWorkflowResult,
    DeveloperProfileSummary,
    RepositoryCandidate,
    WorkflowStep,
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
    "ContributionOpportunity",
    "ContributionWorkflow",
    "ContributionWorkflowResult",
    "Dependency",
    "DeveloperProfileSummary",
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
    "RepositoryCandidate",
    "RequiredSkill",
    "RunInstruction",
    "Technology",
    "TechnologyDetector",
    "TechnologySummary",
    "TestSuggestion",
    "TestingInstruction",
    "WorkflowStep",
    "format_issue_guidance_markdown",
    "format_markdown_report",
    "format_onboarding_markdown",
    "generate_directory_tree",
]
