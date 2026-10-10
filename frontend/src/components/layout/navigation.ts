import { Activity, BarChart3, Bot, CalendarClock, CandlestickChart, Crosshair, FileText, FlaskConical, FolderKanban, Layers, Scale, Settings, Stethoscope, WalletCards, Workflow } from "lucide-react";

export const NAVIGATION_GROUPS = [
  { id: "research", items: [
    { id: "agent", to: "/", icon: Bot },
    // Fork-local pages: the strategy pipeline workbench and its sub-views.
    { id: "workbench", to: "/workbench", icon: Workflow },
    { id: "factorHealth", to: "/workbench/factors", icon: Stethoscope },
    { id: "hunter", to: "/workbench/hunter", icon: Crosshair },
    { id: "reports", to: "/reports", icon: FileText },
    { id: "projects", to: "/projects", icon: FolderKanban },
    { id: "paperTrading", to: "/paper-trading", icon: FlaskConical },
    { id: "portfolio", to: "/portfolio", icon: WalletCards },
  ] },
  { id: "analysis", items: [
    { id: "alphaZoo", to: "/alpha-zoo", icon: Layers },
    { id: "researchLab", to: "/research-lab", icon: FlaskConical },
    { id: "optionsLab", to: "/options", icon: CandlestickChart },
    { id: "portfolioStudio", to: "/portfolio-studio", icon: Scale },
    { id: "correlation", to: "/correlation", icon: BarChart3 },
  ] },
  { id: "automation", items: [
    { id: "scheduled", to: "/scheduled", icon: CalendarClock },
    { id: "runtime", to: "/runtime", icon: Activity },
    { id: "settings", to: "/settings", icon: Settings },
  ] },
] as const;

export type NavigationItem = typeof NAVIGATION_GROUPS[number]["items"][number];

export function isNavigationActive(to: string, pathname: string): boolean {
  return to === "/" ? pathname === "/" || pathname === "/agent"
    : pathname === to || pathname.startsWith(`${to}/`);
}
