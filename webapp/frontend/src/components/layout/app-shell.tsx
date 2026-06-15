import Link from "next/link";
import { Activity, Brain, ClipboardList, PlusCircle } from "lucide-react";

import { ButtonLink } from "@/components/ui/button-link";
import { Separator } from "@/components/ui/separator";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { href: "/", label: "Dashboard", icon: Activity },
  { href: "/jobs", label: "Jobs", icon: ClipboardList },
  { href: "/new", label: "New scan", icon: PlusCircle },
];

export function AppShell({
  children,
  activePath,
}: {
  children: React.ReactNode;
  activePath?: string;
}) {
  return (
    <div className="min-h-screen bg-background">
      <header className="sticky top-0 z-50 border-b border-border/80 bg-card/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <Link href="/" className="flex items-center gap-3">
            <div className="flex size-10 items-center justify-center rounded-xl bg-primary text-primary-foreground shadow-sm">
              <Brain className="size-5" />
            </div>
            <div className="leading-tight">
              <div className="text-sm font-semibold tracking-tight text-foreground">
                UniverSeg Clinical
              </div>
              <div className="text-xs text-muted-foreground">
                Brain tumour segmentation
              </div>
            </div>
          </Link>

          <nav className="hidden items-center gap-1 md:flex">
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = activePath === href;
              return (
                <ButtonLink
                  key={href}
                  href={href}
                  variant={active ? "secondary" : "ghost"}
                  size="sm"
                  className={cn(active && "bg-accent text-accent-foreground")}
                >
                  <Icon className="size-4" />
                  {label}
                </ButtonLink>
              );
            })}
          </nav>

          <ButtonLink href="/new" size="sm" className="md:hidden">
            <PlusCircle className="size-4" />
            New
          </ButtonLink>
        </div>
      </header>

      <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        <main>{children}</main>
      </div>

      <footer className="mt-auto border-t border-border/60 bg-muted/30">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-6 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <span>UniverSeg · In-context learning for glioma MRI segmentation</span>
          <Separator className="sm:hidden" />
          <span>For research & clinical decision support — not diagnostic use alone.</span>
        </div>
      </footer>
    </div>
  );
}
