package fr.spacelab.scanner;

import android.content.Intent;
import android.os.Build;
import android.os.Bundle;
import android.webkit.JavascriptInterface;

import com.getcapacitor.BridgeActivity;

import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;

/**
 * Mise à jour dans l'appli (même principe que Demeures de l'Épouvante) :
 * le bandeau « Nouvelle version » appelle AndroidMaj.installer(url) ; l'appli télécharge l'APK
 * puis le donne à l'installeur Android (il reste une confirmation « Installer » à toucher).
 */
public class MainActivity extends BridgeActivity {
    private static final String ACTION_MAJ = "fr.spacelab.scanner.MAJ";
    private volatile String nonceMaj;

    @Override
    public void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getBridge().getWebView().addJavascriptInterface(new Maj(), "AndroidMaj");
    }

    private void js(final String code) {
        runOnUiThread(new Runnable() { public void run() {
            try { getBridge().getWebView().evaluateJavascript(code, null); } catch (Exception e) { }
        }});
    }

    @Override
    protected void onNewIntent(Intent it) {
        super.onNewIntent(it);
        if (it == null || !ACTION_MAJ.equals(it.getAction())) return;
        // nombre secret de cette mise à jour : une autre appli ne peut pas fabriquer ce message
        String nn = it.getStringExtra("nonce");
        if (nonceMaj == null || !nonceMaj.equals(nn)) return;
        int st = it.getIntExtra(android.content.pm.PackageInstaller.EXTRA_STATUS, -99);
        if (st == android.content.pm.PackageInstaller.STATUS_PENDING_USER_ACTION) {
            Intent conf = (Intent) it.getParcelableExtra(Intent.EXTRA_INTENT);
            if (conf != null) {
                conf.setFlags(conf.getFlags() & ~(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                        | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION | Intent.FLAG_GRANT_PREFIX_URI_PERMISSION));
                conf.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                try { startActivity(conf); } catch (Exception e) { }
            }
        } else if (st == android.content.pm.PackageInstaller.STATUS_SUCCESS) {
            nonceMaj = null;
        } else {
            nonceMaj = null;
            String msg = String.valueOf(it.getStringExtra(android.content.pm.PackageInstaller.EXTRA_STATUS_MESSAGE)).replace("'", " ");
            js("window.majEtat&&majEtat('erreur',0,'installation refusée : " + msg + "')");
        }
    }

    private class Maj {
        @JavascriptInterface
        public void installer(final String adresse) {
            // seule l'adresse du dernier APK publié sur le dépôt SpaceLab est acceptée
            if (adresse == null || !adresse.startsWith("https://github.com/slayer17/spacelab/releases/download/")) {
                js("window.majEtat&&majEtat('erreur',0,'adresse refusée')");
                return;
            }
            new Thread(new Runnable() { public void run() {
                String etape = "connexion";
                try {
                    HttpURLConnection c = (HttpURLConnection) new URL(adresse).openConnection();
                    c.setInstanceFollowRedirects(false);
                    c.setRequestProperty("User-Agent", "spacelab-app");
                    c.setConnectTimeout(15000); c.setReadTimeout(60000);
                    int code = c.getResponseCode();
                    for (int r = 0; r < 3 && code >= 300 && code < 400; r++) {
                        String loc = c.getHeaderField("Location");
                        if (loc == null || !loc.startsWith("https://")
                                || !(new URL(loc).getHost().endsWith("github.com") || new URL(loc).getHost().endsWith("githubusercontent.com")))
                            throw new Exception("redirection refusée");
                        c = (HttpURLConnection) new URL(loc).openConnection();
                        c.setInstanceFollowRedirects(false);
                        c.setRequestProperty("User-Agent", "spacelab-app");
                        c.setConnectTimeout(15000); c.setReadTimeout(60000);
                        code = c.getResponseCode();
                    }
                    if (code != 200) { js("window.majEtat&&majEtat('erreur',0,'code " + code + "')"); return; }
                    long total = c.getContentLength();
                    etape = "installeur";
                    android.content.pm.PackageInstaller pi = getPackageManager().getPackageInstaller();
                    android.content.pm.PackageInstaller.SessionParams sp = new android.content.pm.PackageInstaller.SessionParams(
                            android.content.pm.PackageInstaller.SessionParams.MODE_FULL_INSTALL);
                    int id = pi.createSession(sp);
                    android.content.pm.PackageInstaller.Session se = pi.openSession(id);
                    etape = "telechargement";
                    OutputStream os = se.openWrite("maj.apk", 0, total > 0 ? total : -1);
                    InputStream in = c.getInputStream();
                    byte[] buf = new byte[16384]; int n; long lu = 0; int dernier = -1;
                    while ((n = in.read(buf)) > 0) {
                        os.write(buf, 0, n); lu += n;
                        if (total > 0) {
                            int pc = (int) (lu * 100 / total);
                            if (pc != dernier) { dernier = pc; js("window.majEtat&&majEtat('dl'," + pc + ")"); }
                        }
                    }
                    se.fsync(os); os.close(); in.close();
                    etape = "validation";
                    byte[] rnd = new byte[16]; new java.security.SecureRandom().nextBytes(rnd);
                    nonceMaj = android.util.Base64.encodeToString(rnd, android.util.Base64.NO_WRAP | android.util.Base64.URL_SAFE);
                    Intent ret = new Intent(MainActivity.this, MainActivity.class).setAction(ACTION_MAJ)
                            .putExtra("nonce", nonceMaj).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
                    android.app.PendingIntent pend = android.app.PendingIntent.getActivity(MainActivity.this, 7, ret,
                            android.app.PendingIntent.FLAG_UPDATE_CURRENT | (Build.VERSION.SDK_INT >= 31 ? android.app.PendingIntent.FLAG_MUTABLE : 0));
                    js("window.majEtat&&majEtat('installe')");
                    se.commit(pend.getIntentSender());
                    se.close();
                } catch (Exception e) {
                    String m = (etape + " : " + e.getClass().getSimpleName() + " " + (e.getMessage() == null ? "" : e.getMessage()))
                            .replace("'", " ").replace("\\", "/");
                    js("window.majEtat&&majEtat('erreur',0,'" + m + "')");
                }
            }}).start();
        }
    }
}
