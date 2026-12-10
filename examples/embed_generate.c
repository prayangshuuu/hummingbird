/* embed_generate.c — README embedding example compiled and verified in CI. */
#include <hummingbird/hummingbird.h>

#include <stdio.h>

static int on_token(const char *text_utf8, size_t len, void *user) {
    (void)user;
    fwrite(text_utf8, 1u, len, stdout);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path = (argc > 1) ? argv[1] : "tests/fixtures/tiny_llama";

    hb_model_params mp;
    hb_model_params_default(&mp);
    mp.path = model_path;

    hb_model *model = NULL;
    hb_status st = hb_model_load(&mp, &model);
    if (st != HB_OK) {
        fprintf(stderr, "load failed: %s (%s)\n", hb_status_string(st), hb_last_error_message());
        return 1;
    }

    hb_session *session = NULL;
    st = hb_session_create(model, 0u, &session);
    if (st != HB_OK) {
        fprintf(stderr, "session_create failed: %s\n", hb_last_error_message());
        hb_model_free(model);
        return 1;
    }

    hb_generate_params gp;
    hb_generate_params_default(&gp);
    gp.max_new_tokens = 8u;
    gp.sampling.temperature = 0.0f;

    st = hb_generate(session, "Explain KV caching:", &gp, on_token, NULL);
    printf("\n");

    hb_session_free(session);
    hb_model_free(model);
    return (st == HB_OK) ? 0 : 1;
}
