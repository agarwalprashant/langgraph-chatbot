import { auth0 } from "../lib/auth0";
import ChatPage from "./ChatPage";

export default async function Home() {
  const session = await auth0.getSession();
  if (!session)
    return (
      <main>
        <a href="/auth/login">Log in</a>
      </main>
    );
  return (
    <>
      <a href="/auth/logout">Log out</a>
      <ChatPage />
    </>
  );
}
