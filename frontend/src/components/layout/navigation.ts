import { Crosshair, FlaskConical, Activity, CalendarClock, FolderKanban, Newspaper, Layers, Scale, Settings, Stethoscope, WalletCards, Workflow } from "lucide-react";
import { CorrelationIcon, DeskIcon, PaperIcon, PayoffIcon, ReportIcon, ResearchChat } from "./ResearchIcons";

export const NAVIGATION_ITEMS = [
  { id: "agent", to: "/", icon: ResearchChat },
  { id: "desk", to: "/desk", icon: DeskIcon },
  // Fork-local pages: the strategy pipeline workbench and its sub-views.
  { id: "workbench", to: "/workbench", icon: Workflow },
  { id: "factorHealth", to: "/workbench/factors", icon: Stethoscope },
  { id: "hunter", to: "/workbench/hunter", icon: Crosshair },
  { id: "projects", to: "/projects", icon: FolderKanban },
  { id: "news", to: "/news", icon: Newspaper },
  { id: "reports", to: "/reports", icon: ReportIcon },
  { id: "paperTrading", to: "/paper-trading", icon: PaperIcon },
  { id: "portfolio", to: "/portfolio", icon: WalletCards },
  { id: "alphaZoo", to: "/alpha-zoo", icon: Layers },
  { id: "researchLab", to: "/research-lab", icon: FlaskConical },
  { id: "optionsLab", to: "/options", icon: PayoffIcon },
  { id: "portfolioStudio", to: "/portfolio-studio", icon: Scale },
  { id: "correlation", to: "/correlation", icon: CorrelationIcon },
  { id: "scheduled", to: "/scheduled", icon: CalendarClock },
  { id: "runtime", to: "/runtime", icon: Activity },
  { id: "settings", to: "/settings", icon: Settings },
] as const;

export type NavigationItem = typeof NAVIGATION_ITEMS[number];

export function isNavigationActive(to: string, pathname: string): boolean {
  return to === "/" ? pathname === "/" || pathname === "/agent"
    : pathname === to || pathname.startsWith(`${to}/`);
}
