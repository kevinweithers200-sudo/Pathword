import { redirect } from "next/navigation";

/** Root route → /login. The authenticated entry point is /dashboard, behind
 *  the (app) auth guard. */
export default function Home() {
  redirect("/login");
}
