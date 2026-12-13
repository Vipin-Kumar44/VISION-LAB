import { createBrowserRouter, RouterProvider } from 'react-router-dom'
import { Layout } from '../components/layout/Layout'
import Docs from '../pages/Docs'
import Explore from '../pages/Explore'
import Landing from '../pages/Landing'
import Saved from '../pages/Saved'

const lazyPage = (load: () => Promise<{ default: React.ComponentType }>) => async () => ({ Component: (await load()).default })

const router = createBrowserRouter([
  {
    element: <Layout />,
    children: [
      { path: '/', element: <Landing /> },
      { path: '/explore', element: <Explore /> },
      { path: '/algorithm/:id', lazy: lazyPage(() => import('../pages/WorkspaceEntry')) },
      { path: '/lab', lazy: lazyPage(() => import('../pages/Lab')) },
      { path: '/saved', element: <Saved /> },
      { path: '/docs', element: <Docs /> },
      { path: '*', element: <div className="mx-auto max-w-xl px-5 py-24"><h1 className="text-[40px]">Page not found</h1></div> },
    ],
  },
])

export default function App() { return <RouterProvider router={router} /> }
